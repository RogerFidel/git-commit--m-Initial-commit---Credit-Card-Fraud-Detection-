"""Tests for reliable MP4 export verification and non-empty download payload helpers."""

from __future__ import annotations

from pathlib import Path
import struct

import pytest

from src.config import PATHS
from src.video_export import (
    prepare_validated_mp4_bytes,
    save_mp4_copy_to_directory,
    validate_mp4_artifact,
)


def _atom(tag: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), tag) + body


def _write_minimal_valid_mp4(path: Path) -> bytes:
    ftyp = _atom(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41")
    moov = _atom(b"moov", _atom(b"mvhd", b"\x00" * 16))
    mdat = _atom(b"mdat", b"\x00\x01\x02\x03" * 32)
    raw = ftyp + moov + mdat
    path.write_bytes(raw)
    return raw


def test_validate_rejects_missing_file(tmp_path: Path) -> None:
    status = validate_mp4_artifact(tmp_path / "missing.mp4")
    assert not status.exists
    assert not status.is_valid
    assert status.size_bytes == 0
    assert status.error


def test_validate_rejects_zero_byte_mp4(tmp_path: Path) -> None:
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")

    status = validate_mp4_artifact(empty_mp4)
    assert status.exists
    assert not status.is_valid
    assert status.size_bytes == 0
    assert "0 bytes" in (status.error or "")

    with pytest.raises(ValueError, match="0 bytes"):
        prepare_validated_mp4_bytes(empty_mp4)


def test_validate_rejects_corrupt_non_mp4(tmp_path: Path) -> None:
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"<html><body>Not an MP4</body></html>")

    status = validate_mp4_artifact(bad_mp4)
    assert status.exists
    assert not status.is_valid
    assert not status.has_ftyp


def test_prepare_validated_mp4_bytes_and_copy(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "sample.mp4"
    expected = _write_minimal_valid_mp4(src_mp4)

    events: list[tuple[float, str]] = []
    status, payload = prepare_validated_mp4_bytes(
        src_mp4,
        progress_callback=lambda pct, msg: events.append((pct, msg)),
    )
    assert status.is_valid
    assert status.has_ftyp and status.has_moov and status.has_mdat
    assert len(payload) == len(expected) > 0
    assert events and events[-1][0] == 1.0

    copy_dir = tmp_path / "downloads"
    copied = save_mp4_copy_to_directory(src_mp4, target_dir=copy_dir, filename="out.mp4")
    assert copied.is_file()
    assert copied.stat().st_size == len(expected)


def test_project_showcase_video_is_valid_if_present() -> None:
    video_path = PATHS.outputs / "video" / "FRAUDGUARD_AI_Showcase.mp4"
    if not video_path.exists():
        pytest.skip("Showcase MP4 has not been generated in outputs/video/ yet.")
    status = validate_mp4_artifact(video_path)
    assert status.is_valid, f"Invalid project showcase MP4: {status.error}"
    assert status.size_bytes > 100_000
