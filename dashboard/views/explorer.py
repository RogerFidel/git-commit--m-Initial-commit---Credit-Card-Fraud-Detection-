"""Page 5: Redesigned Dataset & Preprocessing Hub for FRAUDGUARD AI."""

from __future__ import annotations

import json
from typing import Any, Mapping

import pandas as pd
import streamlit as st

from dashboard.chart_themes import build_smote_comparison_plotly
from dashboard.components import render_empty_state, render_stat_card, render_top_navbar
from dashboard.theme import THEME
from src.config import PATHS
from src.data_loader import KAGGLE_DATASET_URL, TARGET_COLUMN
from src.inference import ModelArtifactStatus


def _load_preprocessing_info() -> dict[str, Any] | None:
    """Load real preprocessing metadata JSON if present."""
    path = PATHS.reports / "preprocessing_info.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_explorer_page(
    df: pd.DataFrame | None,
    inventory: Mapping[str, ModelArtifactStatus],
) -> None:
    """Render Page 5: Unified Dataset Explorer & Preprocessing Pipeline Hub."""
    render_top_navbar(
        section="Data & Governance",
        title="Dataset & Preprocessing Hub",
        subtitle="Schema integrity, record inspection, scaling pipeline, and SMOTE balance audit",
        dataset_rows=len(df) if df is not None else None,
        inventory=inventory,
    )

    if df is None:
        render_empty_state(
            "Dataset Not Found",
            f"Place `creditcard.csv` ({KAGGLE_DATASET_URL}) inside `dataset/` to inspect schema and preprocessing metrics.",
            "kaggle datasets download -d mlg-ulb/creditcardfraud -p dataset --unzip",
        )
        return

    n_rows, n_cols = df.shape
    total_missing = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    prep_info = _load_preprocessing_info()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_stat_card("transactions", "Row Count", f"{n_rows:,}", "Total CSV records", THEME["primary"])
    with k2:
        render_stat_card("rate", "Column Count", f"{n_cols}", "Time, V1–V28, Amount, Class", THEME["secondary"])
    with k3:
        render_stat_card("legitimate", "Missing Values", f"{total_missing:,}", "Null entries across dataset", THEME["success"])
    with k4:
        render_stat_card("warning", "Duplicate Rows", f"{dup_rows:,}", "Removed prior to split", THEME["warning"] if dup_rows else THEME["success"])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    tab_explorer, tab_prep = st.tabs(["Dataset Explorer & Schema", "Preprocessing & SMOTE Pipeline"])

    with tab_explorer:
        with st.container(border=True):
            p1, p2 = st.columns([1.0, 2.2])
            with p1:
                if n_rows <= 1:
                    preview_rows = n_rows
                    st.caption(f"Previewing {n_rows} available row")
                else:
                    max_slider = min(200, n_rows)
                    preview_rows = st.slider(
                        "Rows to Preview",
                        min_value=1,
                        max_value=max_slider,
                        value=min(25, max_slider),
                    )
            with p2:
                selected_cols = st.multiselect(
                    "Columns to Display",
                    options=df.columns.tolist(),
                    default=["Time", "V1", "V2", "V3", "V4", "Amount", "Class"] if "V4" in df.columns else df.columns.tolist(),
                )

            display_df = df[selected_cols] if selected_cols else df
            st.dataframe(display_df.head(preview_rows), use_container_width=True, hide_index=True, height=340)

            st.download_button(
                label="Download Preview Slice (CSV)",
                data=display_df.head(preview_rows).to_csv(index=False).encode("utf-8"),
                file_name="creditcard_preview.csv",
                mime="text/csv",
            )

        col_meta, col_cls = st.columns([1.35, 1.0])
        with col_meta:
            st.subheader("Data Types & Missingness Audit")
            schema_df = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Data Type": [str(dt) for dt in df.dtypes],
                    "Non-Null": [int(df[c].notna().sum()) for c in df.columns],
                    "Missing": [int(df[c].isna().sum()) for c in df.columns],
                    "Missing %": [round(float(df[c].isna().mean() * 100.0), 4) for c in df.columns],
                }
            )
            st.dataframe(schema_df, use_container_width=True, hide_index=True, height=330)

        with col_cls:
            st.subheader("Class Distribution")
            counts = df[TARGET_COLUMN].value_counts()
            legit = int(counts.get(0, 0))
            fraud = int(counts.get(1, 0))
            class_df = pd.DataFrame(
                {
                    "Class Code": [0, 1],
                    "Label": ["Legitimate", "Fraudulent"],
                    "Count": [legit, fraud],
                    "Percentage (%)": [
                        round((legit / n_rows) * 100.0, 4) if n_rows else 0.0,
                        round((fraud / n_rows) * 100.0, 4) if n_rows else 0.0,
                    ],
                }
            )
            st.dataframe(class_df, use_container_width=True, hide_index=True)

    with tab_prep:
        if not prep_info:
            render_empty_state(
                "Preprocessing Metadata Not Generated Yet",
                "Run preprocessing to inspect split sizes, scaling configuration, and before/after SMOTE counts.",
                "python main.py --preprocess",
            )
            return

        orig = prep_info.get("original_distribution", {})
        before = prep_info.get("train_before_smote", {})
        after = prep_info.get("train_after_smote", {})
        test_dist = prep_info.get("test_distribution", {})

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                f'<div class="fg-step-card">'
                f'<div style="font-size:0.72rem;font-weight:700;color:{THEME["primary"]};">STAGE 1 · CLEANING</div>'
                f'<div style="font-size:1.15rem;font-weight:800;margin:0.25rem 0;">{prep_info.get("cleaned_rows", 0):,} rows</div>'
                f'<div style="font-size:0.8rem;color:{THEME["muted"]};">Removed {prep_info.get("duplicate_rows_detected", 0):,} duplicates before split to stop train/test overlap.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="fg-step-card" style="border-top-color:{THEME["secondary"]};">'
                f'<div style="font-size:0.72rem;font-weight:700;color:{THEME["secondary"]};">STAGE 2 · STRATIFIED SPLIT</div>'
                f'<div style="font-size:1.15rem;font-weight:800;margin:0.25rem 0;">{before.get("total", 0):,} / {test_dist.get("total", 0):,}</div>'
                f'<div style="font-size:0.8rem;color:{THEME["muted"]};">80% Train / 20% Test preserving {orig.get("fraudulent_pct", 0):.4f}% fraud rate.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                f'<div class="fg-step-card" style="border-top-color:{THEME["warning"]};">'
                f'<div style="font-size:0.72rem;font-weight:700;color:#B45309;">STAGE 3 · ROBUST SCALER</div>'
                f'<div style="font-size:1.15rem;font-weight:800;margin:0.25rem 0;">Time & Amount</div>'
                f'<div style="font-size:0.8rem;color:{THEME["muted"]};">Median & IQR fitted strictly on X_train; V1–V28 passed through.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                f'<div class="fg-step-card" style="border-top-color:{THEME["success"]};">'
                f'<div style="font-size:0.72rem;font-weight:700;color:{THEME["success"]};">STAGE 4 · TRAIN-ONLY SMOTE</div>'
                f'<div style="font-size:1.15rem;font-weight:800;margin:0.25rem 0;">{after.get("total", 0):,} rows</div>'
                f'<div style="font-size:0.8rem;color:{THEME["muted"]};">Balanced 1:1 for supervised training; Isolation Forest & Test stay unresampled.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        st.plotly_chart(build_smote_comparison_plotly(prep_info), use_container_width=True)

        prep_table = pd.DataFrame(
            [
                {
                    "Stage": "Cleaned Dataset",
                    "Total": orig.get("total", 0),
                    "Legitimate (0)": orig.get("legitimate", 0),
                    "Fraudulent (1)": orig.get("fraudulent", 0),
                    "Fraud %": orig.get("fraudulent_pct", 0.0),
                },
                {
                    "Stage": "Train Before SMOTE (Isolation Forest)",
                    "Total": before.get("total", 0),
                    "Legitimate (0)": before.get("legitimate", 0),
                    "Fraudulent (1)": before.get("fraudulent", 0),
                    "Fraud %": before.get("fraudulent_pct", 0.0),
                },
                {
                    "Stage": "Train After SMOTE (Supervised)",
                    "Total": after.get("total", 0),
                    "Legitimate (0)": after.get("legitimate", 0),
                    "Fraudulent (1)": after.get("fraudulent", 0),
                    "Fraud %": after.get("fraudulent_pct", 0.0),
                },
                {
                    "Stage": "Untouched Test Split",
                    "Total": test_dist.get("total", 0),
                    "Legitimate (0)": test_dist.get("legitimate", 0),
                    "Fraudulent (1)": test_dist.get("fraudulent", 0),
                    "Fraud %": test_dist.get("fraudulent_pct", 0.0),
                },
            ]
        )
        st.dataframe(prep_table, use_container_width=True, hide_index=True)
