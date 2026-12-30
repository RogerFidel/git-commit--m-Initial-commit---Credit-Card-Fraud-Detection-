"""Page 3: Redesigned Split-Workbench Fraud Detection Engine."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.chart_themes import BANK_COLORS, build_risk_tier_breakdown_chart, style_banking_figure
from dashboard.components import render_empty_state, render_stat_card, render_top_navbar
from dashboard.theme import THEME
from src.data_loader import SchemaValidationError
from src.inference import (
    MODEL_CATALOG,
    ModelArtifactStatus,
    run_batch_fraud_detection,
    validate_inference_dataframe,
)
from src.preprocessing import FEATURE_COLUMNS


def _execute_and_store_detection(
    source_df: pd.DataFrame,
    source_name: str,
    model_key: str,
) -> None:
    """Run batch inference with spinner, store history, and raise toast alert."""
    with st.spinner("Scaling transaction features and scoring fraud risk..."):
        result = run_batch_fraud_detection(source_df, model_key=model_key)
        st.session_state["last_detection_result"] = result

        history = st.session_state.get("recent_predictions", [])
        history.insert(
            0,
            {
                "Timestamp": datetime.now().strftime("%H:%M:%S"),
                "Source": source_name,
                "Model": result.model_label.split("(")[0].strip(),
                "Records": result.total_transactions,
                "Legitimate": result.legitimate_count,
                "Fraudulent": result.fraud_count,
                "Fraud %": f"{result.fraud_pct:.2f}%",
            },
        )
        st.session_state["recent_predictions"] = history[:10]
    st.toast(
        f"Screened {result.total_transactions:,} records — flagged {result.fraud_count:,} suspicious alerts.",
        icon="🛡️",
    )


def render_detection_page(
    inventory: Mapping[str, ModelArtifactStatus],
    df: pd.DataFrame | None = None,
    comparison_data: dict[str, Any] | None = None,
) -> None:
    """Render Page 3: Split-Workbench Batch Screening & Result Panels."""
    render_top_navbar(
        section="Intelligence",
        title="Fraud Detection Engine",
        subtitle="Screen uploaded transaction CSVs with real trained models and inspect flagged risk alerts",
        dataset_rows=len(df) if df is not None else None,
        inventory=inventory,
    )

    available_models = {
        key: item
        for key, item in inventory.items()
        if key in MODEL_CATALOG and item.exists
    }
    if not inventory["preprocessor"].exists or not available_models:
        render_empty_state(
            "Trained Model Artifacts Required",
            "Place a valid CSV dataset inside `dataset/` or run the training pipeline to enable live scoring.",
            "python main.py --all",
        )
        return

    col_ingest, col_results = st.columns([1.0, 1.45])

    with col_ingest:
        with st.container(border=True):
            st.markdown("<div class='fg-card-title'>1. Transaction Ingestion & Engine Setup</div>", unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Upload Transaction Batch (CSV)",
                type=["csv"],
                key="detection_csv_uploader",
                help="Requires Time, V1–V28, and Amount numeric columns.",
            )

            model_keys = list(available_models.keys())
            default_idx = model_keys.index("random_forest_smote") if "random_forest_smote" in model_keys else 0
            selected_key = st.selectbox(
                "Select Classification / Anomaly Model",
                options=model_keys,
                index=default_idx,
                format_func=lambda k: available_models[k].label,
                key="detection_model_selector",
            )

            # Show real benchmark specs for selected model if available
            if comparison_data and selected_key in comparison_data.get("models", {}):
                m_info = comparison_data["models"][selected_key]
                st.markdown(
                    f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.7rem 0.85rem;margin:0.5rem 0 0.8rem 0;font-size:0.8rem;">'
                    f'<div style="font-weight:700;color:{THEME["text"]};margin-bottom:0.25rem;">Selected Engine Benchmark</div>'
                    f'<div style="color:{THEME["muted"]};">'
                    f'Precision: <b>{m_info["precision"]:.4f}</b> · Recall: <b>{m_info["recall"]:.4f}</b> · '
                    f'PR-AUC: <b>{m_info.get("pr_auc") or 0:.4f}</b>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            uploaded_df: pd.DataFrame | None = None
            schema_ok = False
            if uploaded_file is not None:
                try:
                    uploaded_df = pd.read_csv(uploaded_file)
                    validate_inference_dataframe(uploaded_df)
                    schema_ok = True
                    st.success(f"Schema Verified: {len(uploaded_df):,} records · 30/30 features valid.")
                except pd.errors.EmptyDataError:
                    st.error("Uploaded CSV file is empty (0 bytes or missing header).")
                except pd.errors.ParserError as exc:
                    st.error(f"Uploaded CSV could not be parsed: {exc}")
                except SchemaValidationError as exc:
                    st.error(f"Schema Validation Error: {exc}")
                except Exception as exc:
                    st.error(f"Unable to read uploaded CSV: {exc}")

            run_clicked = st.button(
                "Run Fraud Detection",
                type="primary",
                disabled=not schema_ok,
                use_container_width=True,
            )

            if df is not None:
                st.markdown("<hr style='margin:0.85rem 0;border-color:#E2E8F0;'>", unsafe_allow_html=True)
                st.caption("Quick Evaluator Demo (Untouched Test-Split Sample)")
                if st.button("Screen 250 Real Transactions from Dataset", use_container_width=True):
                    from sklearn.model_selection import train_test_split
                    from src.preprocessing import _clean_dataframe

                    cleaned_df, _ = _clean_dataframe(df, drop_duplicates=True)
                    _, test_slice = train_test_split(
                        cleaned_df,
                        test_size=0.2,
                        stratify=cleaned_df["Class"],
                        random_state=42,
                    )
                    fraud_slice = test_slice.loc[test_slice["Class"] == 1].head(10)
                    legit_slice = test_slice.loc[test_slice["Class"] == 0].head(240)
                    real_sample = pd.concat([legit_slice, fraud_slice], ignore_index=True).loc[:, list(FEATURE_COLUMNS)]
                    try:
                        _execute_and_store_detection(real_sample, "real_test_split_250", selected_key)
                    except Exception as exc:
                        st.error(f"Fraud detection failed: {exc}")

            with st.expander("Expected Input Schema (30 Columns)", expanded=False):
                st.write(", ".join(f"`{col}`" for col in FEATURE_COLUMNS))

        if run_clicked and uploaded_df is not None and uploaded_file is not None:
            try:
                _execute_and_store_detection(uploaded_df, uploaded_file.name, selected_key)
            except Exception as exc:
                st.error(f"Fraud detection failed: {exc}")

    with col_results:
        result = st.session_state.get("last_detection_result")
        if result is None:
            render_empty_state(
                "Awaiting Transaction Batch",
                "Upload a valid transaction CSV on the left (or screen a real 250-record sample from the loaded dataset) "
                "to inspect risk tiers, flagged alerts, and downloadable predictions.",
            )
            return

        # Dynamic Risk Status Banner
        if result.fraud_count == 0:
            banner_bg, banner_border, banner_color = "rgba(22,163,74,0.08)", "#86EFAC", THEME["success"]
            banner_title = "CLEAR — NO FRAUDULENT TRANSACTIONS FLAGGED"
        elif result.fraud_pct < 2.0:
            banner_bg, banner_border, banner_color = "rgba(245,158,11,0.1)", "#FCD34D", "#B45309"
            banner_title = f"ELEVATED RISK — {result.fraud_count:,} SUSPICIOUS TRANSACTIONS FLAGGED"
        else:
            banner_bg, banner_border, banner_color = "rgba(220,38,38,0.09)", "#FCA5A5", THEME["danger"]
            banner_title = f"FRAUD ALERT — {result.fraud_count:,} HIGH-RISK TRANSACTIONS DETECTED"

        st.markdown(
            f'<div class="fg-alert-banner" style="background:{banner_bg};border-color:{banner_border};">'
            f'<div><div style="font-size:0.86rem;font-weight:800;color:{banner_color};">{banner_title}</div>'
            f'<div style="font-size:0.8rem;color:{THEME["muted"]};">Engine: {result.model_label} · Latency: {result.inference_seconds:.4f}s</div></div>'
            f'<span class="fg-badge-pill fg-badge-primary">{result.fraud_pct:.2f}% Flagged</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_stat_card("transactions", "Screened", f"{result.total_transactions:,}", "Batch volume", THEME["primary"])
        with r2:
            render_stat_card("legitimate", "Cleared", f"{result.legitimate_count:,}", "Legitimate predictions", THEME["success"])
        with r3:
            render_stat_card("fraud", "Flagged", f"{result.fraud_count:,}", f"{result.fraud_pct:.2f}% alert rate", THEME["danger"])
        with r4:
            render_stat_card("warning", "Exposure", f"${result.flagged_amount:,.2f}", "Flagged dollar volume", THEME["warning"])

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        score_col = "Fraud Probability" if "Fraud Probability" in result.results_df.columns else "Anomaly Score"
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(build_risk_tier_breakdown_chart(result.results_df), use_container_width=True)
        with ch2:
            hist = go.Figure()
            for label, color in (("Legitimate", BANK_COLORS["success"]), ("Fraudulent", BANK_COLORS["danger"])):
                subset = result.results_df.loc[result.results_df["Prediction_Label"] == label, score_col]
                if not subset.empty:
                    hist.add_trace(go.Histogram(x=subset, name=label, marker={"color": color, "opacity": 0.72}, nbinsx=30))
            hist.update_layout(barmode="overlay")
            hist.update_xaxes(title_text=score_col)
            hist.update_yaxes(title_text="Count")
            style_banking_figure(hist, f"{score_col} Distribution", "Separation across predicted classes", height=330)
            st.plotly_chart(hist, use_container_width=True)

        view_filter = st.radio(
            "Filter Prediction Results",
            options=["All Predictions", "Fraudulent Only", "Legitimate Only"],
            horizontal=True,
            key="detection_result_filter",
        )
        view_df = result.results_df
        if view_filter == "Fraudulent Only":
            view_df = view_df.loc[view_df["Prediction"] == 1]
        elif view_filter == "Legitimate Only":
            view_df = view_df.loc[view_df["Prediction"] == 0]

        priority_cols = [
            c for c in ("Time", "Amount", "Prediction", "Prediction_Label", score_col, "Risk_Tier") if c in view_df.columns
        ]
        other_cols = [c for c in view_df.columns if c not in priority_cols]
        st.dataframe(view_df[priority_cols + other_cols].head(500), use_container_width=True, hide_index=True, height=300)

        st.download_button(
            label="Download Prediction Results (CSV)",
            data=result.results_df.to_csv(index=False).encode("utf-8"),
            file_name=f"fraudguard_predictions_{result.model_key}.csv",
            mime="text/csv",
        )
