"""Validated MP4 export, container inspection, and reliable download helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import struct
import subprocess
from typing import Callable


@dataclass(frozen=True)
class VideoExportStatus:
    """Verification summary for an exported MP4 artifact."""

    path: Path
    exists: bool
    is_valid: bool
    size_bytes: int
    has_ftyp: bool
    has_moov: bool
    has_mdat: bool
    video_codec: str | None = None
    audio_codec: str | None = None
    pixel_format: str | None = None
    resolution: str | None = None
    duration_sec: float = 0.0
    error: str | None = None


def _inspect_mp4_boxes(video_path: Path) -> tuple[bool, bool, bool]:
    """Scan top-level ISO BMFF atoms for ftyp, moov, and mdat presence."""
    file_size = video_path.stat().st_size
    has_ftyp = False
    has_moov = False
    has_mdat = False

    with video_path.open("rb") as handle:
        offset = 0
        box_index = 0
        while offset + 8 <= file_size and box_index < 256:
            handle.seek(offset)
            header = handle.read(8)
            if len(header) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", header)
            if box_index == 0 and box_type != b"ftyp":
                return False, False, False

            header_len = 8
            if box_size == 1:
                ext = handle.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
                header_len = 16
            elif box_size == 0:
                box_size = file_size - offset

            if box_size < header_len or offset + box_size > file_size:
                break

            if box_type == b"ftyp":
                has_ftyp = True
            elif box_type == b"moov":
                has_moov = True
            elif box_type == b"mdat" and box_size > header_len:
                has_mdat = True

            offset += box_size
            box_index += 1

    return has_ftyp, has_moov, has_mdat


def _find_ffmpeg_executable() -> str | None:
    """Locate an available ffmpeg executable without requiring optional packages."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _probe_with_ffmpeg(video_path: Path) -> dict[str, object]:
    """Extract duration, video/audio codecs, pixel format, and resolution if ffmpeg is present."""
    ffmpeg_exe = _find_ffmpeg_executable()
    if not ffmpeg_exe:
        return {}

    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(video_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    stderr = proc.stderr or ""
    info: dict[str, object] = {}

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if dur_match:
        info["duration_sec"] = (
            int(dur_match.group(1)) * 3600
            + int(dur_match.group(2)) * 60
            + float(dur_match.group(3))
        )

    vid_match = re.search(r"Stream #\d+:\d+.*Video:\s*([^,\s]+),\s*([^,\s(]+).*?,\s*(\d{3,4}x\d{3,4})", stderr)
    if vid_match:
        info["video_codec"] = vid_match.group(1)
        info["pixel_format"] = vid_match.group(2)
        info["resolution"] = vid_match.group(3)

    aud_match = re.search(r"Stream #\d+:\d+.*Audio:\s*([^,\s]+)", stderr)
    if aud_match:
        info["audio_codec"] = aud_match.group(1)

    return info


def validate_mp4_artifact(video_path: Path | str, require_audio: bool = False) -> VideoExportStatus:
    """Validate that an exported MP4 exists, is non-empty, and holds real MP4 container data."""
    path = Path(video_path)
    if not path.exists():
        return VideoExportStatus(
            path=path,
            exists=False,
            is_valid=False,
            size_bytes=0,
            has_ftyp=False,
            has_moov=False,
            has_mdat=False,
            error="Exported MP4 file does not exist.",
        )

    if not path.is_file():
        return VideoExportStatus(
            path=path,
            exists=True,
            is_valid=False,
            size_bytes=0,
            has_ftyp=False,
            has_moov=False,
            has_mdat=False,
            error="Target video path is not a regular file.",
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        return VideoExportStatus(
            path=path,
            exists=True,
            is_valid=False,
            size_bytes=0,
            has_ftyp=False,
            has_moov=False,
            has_mdat=False,
            error="Exported video file is 0 bytes (empty file).",
        )

    has_ftyp, has_moov, has_mdat = _inspect_mp4_boxes(path)
    if not (has_ftyp and has_moov and has_mdat):
        missing = [
            name
            for name, present in (("ftyp", has_ftyp), ("moov", has_moov), ("mdat", has_mdat))
            if not present
        ]
        return VideoExportStatus(
            path=path,
            exists=True,
            is_valid=False,
            size_bytes=size_bytes,
            has_ftyp=has_ftyp,
            has_moov=has_moov,
            has_mdat=has_mdat,
            error=f"Invalid MP4 container (missing valid {', '.join(missing)} atom(s)).",
        )

    probe = _probe_with_ffmpeg(path)
    video_codec = probe.get("video_codec")
    audio_codec = probe.get("audio_codec")
    pixel_format = probe.get("pixel_format")
    resolution = probe.get("resolution")
    duration_sec = float(probe.get("duration_sec", 0.0) or 0.0)

    if probe:
        if not video_codec or duration_sec <= 0.0:
            return VideoExportStatus(
                path=path,
                exists=True,
                is_valid=False,
                size_bytes=size_bytes,
                has_ftyp=has_ftyp,
                has_moov=has_moov,
                has_mdat=has_mdat,
                video_codec=str(video_codec) if video_codec else None,
                audio_codec=str(audio_codec) if audio_codec else None,
                pixel_format=str(pixel_format) if pixel_format else None,
                resolution=str(resolution) if resolution else None,
                duration_sec=duration_sec,
                error="MP4 container has no decodable video stream.",
            )
        if require_audio and not audio_codec:
            return VideoExportStatus(
                path=path,
                exists=True,
                is_valid=False,
                size_bytes=size_bytes,
                has_ftyp=has_ftyp,
                has_moov=has_moov,
                has_mdat=has_mdat,
                video_codec=str(video_codec),
                audio_codec=None,
                pixel_format=str(pixel_format) if pixel_format else None,
                resolution=str(resolution) if resolution else None,
                duration_sec=duration_sec,
                error="MP4 container is missing an audio track.",
            )

    return VideoExportStatus(
        path=path,
        exists=True,
        is_valid=True,
        size_bytes=size_bytes,
        has_ftyp=has_ftyp,
        has_moov=has_moov,
        has_mdat=has_mdat,
        video_codec=str(video_codec) if video_codec else None,
        audio_codec=str(audio_codec) if audio_codec else None,
        pixel_format=str(pixel_format) if pixel_format else None,
        resolution=str(resolution) if resolution else None,
        duration_sec=duration_sec,
        error=None,
    )


def prepare_validated_mp4_bytes(
    video_path: Path | str,
    progress_callback: Callable[[float, str], None] | None = None,
    require_audio: bool = False,
) -> tuple[VideoExportStatus, bytes]:
    """Validate an MP4 artifact and read its verified byte payload into memory."""
    if progress_callback:
        progress_callback(0.20, "Checking exported MP4 container integrity...")

    status = validate_mp4_artifact(video_path, require_audio=require_audio)
    if not status.is_valid:
        raise ValueError(status.error or "Video validation failed.")

    if progress_callback:
        progress_callback(0.65, f"Loading {status.size_bytes:,} verified bytes into export buffer...")

    payload = status.path.read_bytes()
    if len(payload) == 0 or len(payload) != status.size_bytes:
        raise ValueError(
            f"Export payload mismatch: read {len(payload)} bytes vs {status.size_bytes} bytes on disk."
        )

    if progress_callback:
        progress_callback(1.0, f"Export ready ({len(payload):,} bytes verified).")

    return status, payload


def save_mp4_copy_to_directory(
    video_path: Path | str,
    target_dir: Path | str | None = None,
    filename: str = "FRAUDGUARD_AI_Showcase.mp4",
) -> Path:
    """Write a verified local copy of the MP4 video into a user-accessible directory."""
    status, payload = prepare_validated_mp4_bytes(video_path)
    dest_dir = Path(target_dir) if target_dir is not None else (Path.home() / "Downloads")
    if not dest_dir.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)

    dest_path = dest_dir / filename
    tmp_path = dest_dir / f".{filename}.tmp"
    try:
        tmp_path.write_bytes(payload)
        tmp_path.replace(dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    dest_status = validate_mp4_artifact(dest_path)
    if not dest_status.is_valid or dest_status.size_bytes != status.size_bytes:
        raise RuntimeError(dest_status.error or "Saved copy failed integrity verification.")

    return dest_path
