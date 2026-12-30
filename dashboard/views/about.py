"""Page 6: Architecture & Methodology for FRAUDGUARD AI."""

from __future__ import annotations

from typing import Mapping

import streamlit as st

from dashboard.components import render_top_navbar
from dashboard.theme import THEME
from src.config import PATHS
from src.inference import ModelArtifactStatus
from src.video_export import (
    prepare_validated_mp4_bytes,
    save_mp4_copy_to_directory,
    validate_mp4_artifact,
)


def render_about_page(
    inventory: Mapping[str, ModelArtifactStatus],
    dataset_rows: int | None = None,
) -> None:
    """Render Page 6: Clean banking architecture and methodology documentation."""
    render_top_navbar(
        section="Data & Governance",
        title="Architecture & Methodology",
        subtitle="Intelligence That Protects Every Transaction — Engineering & ML Standards",
        dataset_rows=dataset_rows,
        inventory=inventory,
    )

    st.markdown(
        f'<div class="fg-white-card">'
        f'<div class="fg-card-title">Platform Overview</div>'
        f'<p style="color:{THEME["muted"]};line-height:1.65;margin:0;">'
        f'<strong style="color:{THEME["text"]};">FRAUDGUARD AI</strong> is an institutional-grade Credit Card Fraud '
        f'Detection platform combining unsupervised anomaly detection (<strong style="color:{THEME["primary"]};">Isolation Forest</strong>) '
        f'with a comprehensive SMOTE-balanced supervised benchmark suite (<strong style="color:{THEME["secondary"]};">Random Forest, '
        f'Logistic Regression, Decision Tree, XGBoost, and LightGBM</strong>). All preprocessing, scaling, training, evaluation, '
        f'and batch inference pipelines enforce zero data leakage and identical test-set evaluation.'
        f'</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="fg-white-card">'
            f'<div class="fg-card-title">Technology Stack</div>'
            f'<ul style="color:{THEME["muted"]};line-height:1.75;padding-left:1.2rem;margin:0;">'
            f'<li><strong style="color:{THEME["text"]};">Runtime:</strong> Python 3.13</li>'
            f'<li><strong style="color:{THEME["text"]};">Data Engineering:</strong> NumPy, Pandas, SciPy</li>'
            f'<li><strong style="color:{THEME["text"]};">Machine Learning:</strong> Scikit-learn, Imbalanced-learn, XGBoost, LightGBM, Joblib</li>'
            f'<li><strong style="color:{THEME["text"]};">Analytics & UI:</strong> Streamlit, Plotly, Matplotlib, Seaborn</li>'
            f'<li><strong style="color:{THEME["text"]};">Quality Assurance:</strong> Pytest & Streamlit AppTest suite</li>'
            f'</ul></div>',
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f'<div class="fg-white-card">'
            f'<div class="fg-card-title">Leakage-Free ML Pipeline</div>'
            f'<ol style="color:{THEME["muted"]};line-height:1.75;padding-left:1.2rem;margin:0;">'
            f'<li><strong style="color:{THEME["text"]};">Auto-Discovery & Validation:</strong> CSV detection, 31-column schema & numeric checks.</li>'
            f'<li><strong style="color:{THEME["text"]};">Deduplication & Split:</strong> Duplicate cleanup followed by stratified 80/20 split.</li>'
            f'<li><strong style="color:{THEME["text"]};">Train-Only Scaling:</strong> <code>RobustScaler</code> fitted on <code>X_train</code> for <code>Time</code> & <code>Amount</code>.</li>'
            f'<li><strong style="color:{THEME["text"]};">Separated Training:</strong> Unresampled training for Isolation Forest; SMOTE for supervised models.</li>'
            f'<li><strong style="color:{THEME["text"]};">Identical Test Audit:</strong> Precision, Recall, F1, ROC-AUC, PR-AUC & Confusion Matrices.</li>'
            f'</ol></div>',
            unsafe_allow_html=True,
        )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f'<div class="fg-white-card">'
            f'<div class="fg-card-title" style="color:{THEME["primary"]};">Isolation Forest (Unsupervised)</div>'
            f'<p style="color:{THEME["muted"]};line-height:1.6;margin:0;">'
            f'Recursively isolates transactions via random feature splits. Rare anomalies require shorter average tree path lengths. '
            f'Trained strictly on unresampled scaled training features so real-world fraud prevalence is preserved.'
            f'</p></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="fg-white-card">'
            f'<div class="fg-card-title" style="color:{THEME["secondary"]};">SMOTE Supervised Benchmarks</div>'
            f'<p style="color:{THEME["muted"]};line-height:1.6;margin:0;">'
            f'Synthesizes minority-class samples strictly inside the scaled training split to prevent majority-class bias in '
            f'Random Forest, Logistic Regression, Decision Tree, XGBoost, and LightGBM while keeping test data untouched.'
            f'</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="fg-white-card">'
        f'<div class="fg-card-title" style="color:{THEME["danger"]};">Operational Considerations & Limitations</div>'
        f'<ul style="color:{THEME["muted"]};line-height:1.7;padding-left:1.2rem;margin:0;">'
        f'<li><strong style="color:{THEME["text"]};">Anonymized PCA Features (V1–V28):</strong> Raw merchant, geo, and device context are obfuscated.</li>'
        f'<li><strong style="color:{THEME["text"]};">Unsupervised False Alarms:</strong> Isolation Forest flags statistical outliers even when transactions are legitimate.</li>'
        f'<li><strong style="color:{THEME["text"]};">Concept Drift:</strong> Production deployment requires periodic retraining and business-calibrated alert thresholds.</li>'
        f'</ul></div>',
        unsafe_allow_html=True,
    )

    video_path = PATHS.outputs / "video" / "FRAUDGUARD_AI_Showcase.mp4"
    status = validate_mp4_artifact(video_path)
    with st.container(border=True):
        if not status.exists or not status.is_valid:
            st.markdown(
                f'<div class="fg-card-title" style="color:{THEME["danger"]};">Project Showcase Video Unavailable</div>',
                unsafe_allow_html=True,
            )
            st.error(status.error or "No valid exported MP4 file is available for download.")
            return

        size_mb = status.size_bytes / (1024 * 1024)
        meta_parts = [f"{size_mb:.2f} MB ({status.size_bytes:,} bytes)"]
        if status.resolution:
            meta_parts.append(status.resolution)
        if status.video_codec:
            meta_parts.append(status.video_codec.upper())
        if status.audio_codec:
            meta_parts.append(status.audio_codec.upper())
        if status.duration_sec > 0:
            meta_parts.append(f"{status.duration_sec:.1f}s")
        meta_label = " · ".join(meta_parts)

        st.markdown(
            f'<div class="fg-card-title">Project Showcase Video ({meta_label})</div>',
            unsafe_allow_html=True,
        )
        st.video(str(video_path))

        cache_sig = (str(video_path), status.size_bytes, video_path.stat().st_mtime_ns)
        if st.session_state.get("_mp4_export_sig") != cache_sig:
            progress_bar = st.progress(0.0, text="Validating MP4 export buffer...")
            try:
                _, mp4_bytes = prepare_validated_mp4_bytes(
                    video_path,
                    progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
                )
                st.session_state["_mp4_export_sig"] = cache_sig
                st.session_state["_mp4_export_bytes"] = mp4_bytes
                progress_bar.empty()
            except Exception as exc:
                progress_bar.empty()
                st.session_state.pop("_mp4_export_sig", None)
                st.session_state.pop("_mp4_export_bytes", None)
                st.error(f"Export preparation failed: {exc}")
                return

        mp4_bytes = st.session_state.get("_mp4_export_bytes", b"")
        if not isinstance(mp4_bytes, (bytes, bytearray)) or len(mp4_bytes) == 0:
            st.error("Export buffer is empty (0 bytes). Download disabled.")
            return

        st.caption(
            f"Export verified ready: {len(mp4_bytes):,} bytes · ISO BMFF atoms (ftyp/moov/mdat) present."
        )
        dl_col, save_col = st.columns([1, 1])
        with dl_col:
            clicked_dl = st.download_button(
                label="Download MP4",
                data=mp4_bytes,
                file_name="FRAUDGUARD_AI_Showcase.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )
            if clicked_dl:
                st.success(f"Download served: {len(mp4_bytes):,} bytes (FRAUDGUARD_AI_Showcase.mp4).")
        with save_col:
            if st.button("Save Verified Copy to Downloads", use_container_width=True):
                save_prog = st.progress(0.15, text="Writing verified MP4 copy...")
                try:
                    saved_path = save_mp4_copy_to_directory(video_path)
                    save_prog.progress(1.0, text="Verified copy written.")
                    st.success(
                        f"Export saved & verified ({saved_path.stat().st_size:,} bytes): {saved_path}"
                    )
                except Exception as exc:
                    save_prog.empty()
                    st.error(f"Could not save local MP4 copy: {exc}")
