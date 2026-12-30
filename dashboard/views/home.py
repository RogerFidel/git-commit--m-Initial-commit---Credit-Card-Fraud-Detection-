"""Page 1: Executive Risk Command Center for FRAUDGUARD AI."""

from __future__ import annotations

import json
from typing import Any, Mapping

import pandas as pd
import streamlit as st

from dashboard.chart_themes import (
    build_composition_ring_chart,
    build_hourly_risk_combo_chart,
    build_model_leaderboard_chart,
)
from dashboard.components import (
    render_empty_state,
    render_hero_metric_card,
    render_stat_card,
    render_top_navbar,
)
from dashboard.theme import THEME
from src.config import PATHS
from src.data_loader import KAGGLE_DATASET_URL, TARGET_COLUMN
from src.eda import EDAResult
from src.inference import ModelArtifactStatus


def _load_preprocessing_summary() -> dict[str, Any] | None:
    """Load real preprocessing metadata JSON if present."""
    path = PATHS.reports / "preprocessing_info.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_dashboard_page(
    df: pd.DataFrame | None,
    eda: EDAResult | None,
    inventory: Mapping[str, ModelArtifactStatus],
    comparison_data: dict[str, Any] | None,
) -> None:
    """Render the redesigned Executive Risk Overview."""
    render_top_navbar(
        section="Risk Command Center",
        title="Welcome to FraudGuard AI",
        subtitle="Real-Time Transaction Intelligence & Enterprise Fraud Monitoring",
        dataset_rows=eda.n_rows if eda is not None else None,
        inventory=inventory,
    )

    last_batch = st.session_state.get("last_detection_result")
    prep_info = _load_preprocessing_summary()

    # Determine champion model metrics from real comparison_data (filtered to existing models)
    hero_label = "Fraud Detection Rate (Recall)"
    hero_value = "--"
    hero_sub = "Train & evaluate models to measure fraud capture (TP / [TP + FN])"
    hero_badge = "PENDING"

    if comparison_data and comparison_data.get("models"):
        live_models = {
            k: v
            for k, v in comparison_data["models"].items()
            if k in inventory and inventory[k].exists
        }
        if live_models:
            best = max(live_models.values(), key=lambda m: float(m.get("pr_auc") or 0.0))
            champion_name = best["model_name"]
            recall_pct = float(best.get("recall", 0.0)) * 100.0
            pr_auc = best.get("pr_auc")
            prec = float(best.get("precision", 0.0)) * 100.0
            cm = best.get("confusion_matrix", {})
            tp = int(cm.get("tp", 0))
            fn = int(cm.get("fn", 0))
            hero_value = f"{recall_pct:.2f}%"
            hero_sub = (
                f"{champion_name} · Caught {tp}/{tp + fn} test frauds · Precision {prec:.2f}% · PR-AUC {pr_auc:.4f}"
                if pr_auc is not None
                else f"{champion_name} · Caught {tp}/{tp + fn} test frauds"
            )
            hero_badge = "ACTIVE CHAMPION"
    elif last_batch is not None:
        hero_label = "Batch Flagged Rate"
        hero_value = f"{last_batch.fraud_pct:.2f}%"
        hero_sub = f"Predicted fraud share in latest batch ({last_batch.model_key})"
        hero_badge = "BATCH SCORED"

    if eda is not None and df is not None:
        total_tx = f"{eda.n_rows:,}"
        legit_tx = f"{eda.legitimate_count:,}"
        fraud_tx = f"{eda.fraud_count:,}"
        fraud_exposure = float(df.loc[df[TARGET_COLUMN] == 1, "Amount"].sum())
        total_sub = f"{eda.time_summary['duration_hours']:.1f}h span (2 days) · {eda.n_columns} features"
        legit_sub = f"{eda.legitimate_pct:.4f}% verified normal volume"
        fraud_sub = f"{eda.fraud_pct:.4f}% rate · ${fraud_exposure:,.2f} exposure"
    elif last_batch is not None:
        total_tx = f"{last_batch.total_transactions:,}"
        legit_tx = f"{last_batch.legitimate_count:,}"
        fraud_tx = f"{last_batch.fraud_count:,}"
        total_sub = "Scored in active session batch"
        legit_sub = "Cleared transactions"
        fraud_sub = f"${last_batch.flagged_amount:,.2f} flagged exposure"
    else:
        total_tx = "--"
        legit_tx = "--"
        fraud_tx = "--"
        total_sub = "No CSV dataset loaded"
        legit_sub = "Awaiting dataset"
        fraud_sub = "Awaiting dataset"

    # Row 1: Asymmetric Executive KPI Grid
    k_hero, k1, k2, k3 = st.columns([1.25, 1.0, 1.0, 1.0])
    with k_hero:
        render_hero_metric_card(hero_label, hero_value, hero_sub, hero_badge)
    with k1:
        render_stat_card("transactions", "Total Transactions", total_tx, total_sub, THEME["primary"])
    with k2:
        render_stat_card("legitimate", "Legitimate Cleared", legit_tx, legit_sub, THEME["success"])
    with k3:
        render_stat_card("fraud", "Fraudulent Alerts", fraud_tx, fraud_sub, THEME["danger"])

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # Row 2: Dual-Axis Hourly Risk Curve + Composition Ring
    if eda is not None:
        c_left, c_right = st.columns([1.65, 1.0])
        with c_left:
            st.plotly_chart(build_hourly_risk_combo_chart(eda), use_container_width=True)
        with c_right:
            st.plotly_chart(build_composition_ring_chart(eda), use_container_width=True)
    else:
        render_empty_state(
            "Dataset Required for Risk Telemetry",
            f"Place `creditcard.csv` from Kaggle ({KAGGLE_DATASET_URL}) into `dataset/` to unlock live volume, "
            "fraud concentration, and model benchmark telemetry.",
            "python main.py --all",
        )

    # Row 3: Model Leaderboard + Operational Tabs
    b_left, b_right = st.columns([1.15, 1.0])
    with b_left:
        if comparison_data and comparison_data.get("models"):
            filtered_comp = {
                **comparison_data,
                "models": {
                    k: v
                    for k, v in comparison_data["models"].items()
                    if k in inventory and inventory[k].exists
                },
            }
            if filtered_comp["models"]:
                st.plotly_chart(build_model_leaderboard_chart(filtered_comp), use_container_width=True)
            else:
                render_empty_state(
                    "Model Leaderboard Unavailable",
                    "Trained model artifacts were not found on disk. Run training to populate the leaderboard.",
                    "python main.py --train",
                )
        else:
            render_empty_state(
                "Model Leaderboard Unavailable",
                "Run model training and evaluation to compare Isolation Forest and SMOTE-supervised models.",
                "python main.py --train",
            )

    with b_right:
        tab_status, tab_recent = st.tabs(["Pipeline & Model Registry", "Recent Batch Detections"])
        with tab_status:
            if prep_info:
                before = prep_info.get("train_before_smote", {})
                after = prep_info.get("train_after_smote", {})
                st.markdown(
                    f'<div class="fg-white-card" style="padding:0.9rem 1.05rem;">'
                    f'<div style="font-size:0.84rem;font-weight:700;color:{THEME["text"]};margin-bottom:0.3rem;">Preprocessing & SMOTE Status</div>'
                    f'<div style="font-size:0.8rem;color:{THEME["muted"]};">'
                    f'Cleaned: <b>{prep_info.get("cleaned_rows", 0):,}</b> · '
                    f'Train Before SMOTE: <b>{before.get("total", 0):,}</b> · '
                    f'After SMOTE: <b>{after.get("total", 0):,}</b> (1:1)'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            registry_rows = [
                {
                    "Artifact": item.label.split("(")[0].strip(),
                    "Status": "Ready" if item.exists else "Missing",
                    "Size (KB)": f"{item.size_kb:,.1f}" if item.size_kb is not None else "--",
                    "Updated": item.updated_at or "--",
                }
                for item in inventory.values()
            ]
            st.dataframe(pd.DataFrame(registry_rows), use_container_width=True, hide_index=True, height=255)

        with tab_recent:
            recent_runs = st.session_state.get("recent_predictions", [])
            if recent_runs:
                st.dataframe(pd.DataFrame(recent_runs), use_container_width=True, hide_index=True)
            elif last_batch is not None:
                cols = [
                    c for c in ("Time", "Amount", "Prediction_Label", "Risk_Tier", "Fraud Probability", "Anomaly Score")
                    if c in last_batch.results_df.columns
                ]
                st.dataframe(last_batch.results_df[cols].head(10), use_container_width=True, hide_index=True)
            else:
                st.info("No batch detections executed yet. Open **Fraud Detection** to screen a CSV batch.")
