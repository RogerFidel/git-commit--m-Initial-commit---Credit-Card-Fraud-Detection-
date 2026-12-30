"""Page 2: Redesigned Transaction Analytics Hub for FRAUDGUARD AI."""

from __future__ import annotations

from typing import Mapping

import pandas as pd
import streamlit as st

from dashboard.chart_themes import (
    build_composition_ring_chart,
    build_elapsed_48h_chart,
    build_hourly_risk_combo_chart,
    style_banking_figure,
)
from dashboard.components import render_empty_state, render_stat_card, render_top_navbar
from dashboard.theme import THEME
from src.data_loader import KAGGLE_DATASET_URL, TARGET_COLUMN
from src.eda import compute_eda
from src.inference import ModelArtifactStatus
from src.visualizations import (
    create_amount_and_correlation_analysis_chart,
    create_amount_histogram,
    create_correlation_heatmap,
    create_time_analysis_chart,
    create_transaction_distribution_bar_chart,
)


def render_analytics_page(
    df: pd.DataFrame | None,
    inventory: Mapping[str, ModelArtifactStatus],
) -> None:
    """Render Page 2: Tabbed Transaction Analytics with preset filters."""
    render_top_navbar(
        section="Monitoring",
        title="Transaction Analytics",
        subtitle="Behavioral distribution, monetary anomalies, temporal spikes, and PCA correlations",
        dataset_rows=len(df) if df is not None else None,
        inventory=inventory,
    )

    if df is None:
        render_empty_state(
            "Dataset Required for Transaction Analytics",
            f"Download the Kaggle Credit Card Fraud dataset ({KAGGLE_DATASET_URL}) and place it inside `dataset/`.",
            "kaggle datasets download -d mlg-ulb/creditcardfraud -p dataset --unzip",
        )
        return

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.0, 1.1, 1.2])
        min_amt = float(df["Amount"].min())
        max_amt = float(df["Amount"].max())
        with f1:
            class_filter = st.selectbox(
                "Transaction Segment",
                options=["All Transactions", "Legitimate Only (0)", "Fraudulent Only (1)"],
                key="analytics_class_filter",
            )
        with f2:
            amt_preset = st.selectbox(
                "Amount Tier Preset",
                options=["Full Range", "Micro (< $10)", "Standard ($10 – $200)", "High-Value (> $200)", "Custom Range"],
                key="analytics_amount_preset",
            )
        with f3:
            hour_range = st.slider(
                "Hour of Day Window",
                min_value=0,
                max_value=23,
                value=(0, 23),
                key="analytics_hour_range",
            )

        if amt_preset == "Micro (< $10)":
            amt_mask = df["Amount"] < 10.0
        elif amt_preset == "Standard ($10 – $200)":
            amt_mask = (df["Amount"] >= 10.0) & (df["Amount"] <= 200.0)
        elif amt_preset == "High-Value (> $200)":
            amt_mask = df["Amount"] > 200.0
        elif amt_preset == "Custom Range":
            amt_range = st.slider(
                "Custom Amount Range (USD)",
                min_value=min_amt,
                max_value=max(max_amt, min_amt + 1.0),
                value=(min_amt, max(max_amt, min_amt + 1.0)),
                key="analytics_amount_range",
            )
            amt_mask = (df["Amount"] >= amt_range[0]) & (df["Amount"] <= amt_range[1])
        else:
            amt_mask = pd.Series(True, index=df.index)

    hours = ((df["Time"] // 3600) % 24).astype(int)
    mask = amt_mask & (hours >= hour_range[0]) & (hours <= hour_range[1])
    if class_filter == "Legitimate Only (0)":
        mask &= df[TARGET_COLUMN] == 0
    elif class_filter == "Fraudulent Only (1)":
        mask &= df[TARGET_COLUMN] == 1

    filtered = df.loc[mask]
    if filtered.empty:
        st.warning("No transactions match the selected filters. Adjust your criteria above.")
        return

    filtered_eda = compute_eda(filtered)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_stat_card("transactions", "Filtered Records", f"{filtered_eda.n_rows:,}", "Matching active criteria", THEME["primary"])
    with s2:
        render_stat_card("fraud", "Fraudulent Cases", f"{filtered_eda.fraud_count:,}", f"{filtered_eda.fraud_pct:.4f}% fraud rate", THEME["danger"])
    with s3:
        median_amt = filtered_eda.amount_summary["overall"].get("median", 0.0)
        render_stat_card("rate", "Median Amount", f"${median_amt:,.2f}", "50th percentile ticket size", THEME["secondary"])
    with s4:
        mean_amt = filtered_eda.amount_summary["overall"].get("mean", 0.0)
        render_stat_card("legitimate", "Mean Amount", f"${mean_amt:,.2f}", f"Max: ${filtered_eda.amount_summary['overall'].get('max', 0.0):,.2f}", THEME["success"])

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    tab_dist, tab_time, tab_corr = st.tabs(
        ["Class & Amount Distribution", "Temporal Risk Patterns", "PCA Feature Correlations"]
    )

    with tab_dist:
        c_left, c_right = st.columns([1.0, 1.25])
        with c_left:
            st.plotly_chart(build_composition_ring_chart(filtered_eda), use_container_width=True)
        with c_right:
            bar_fig = style_banking_figure(create_transaction_distribution_bar_chart(filtered_eda), height=390)
            st.plotly_chart(bar_fig, use_container_width=True)

        hist_fig = style_banking_figure(create_amount_histogram(filtered), height=440)
        st.plotly_chart(hist_fig, use_container_width=True)

    with tab_time:
        st.plotly_chart(build_hourly_risk_combo_chart(filtered_eda), use_container_width=True)
        if filtered_eda.elapsed_hourly_breakdown:
            st.plotly_chart(build_elapsed_48h_chart(filtered_eda), use_container_width=True)
        time_fig = style_banking_figure(create_time_analysis_chart(filtered_eda), height=560)
        st.plotly_chart(time_fig, use_container_width=True)

    with tab_corr:
        if filtered[TARGET_COLUMN].nunique() > 1:
            corr_fig = style_banking_figure(
                create_amount_and_correlation_analysis_chart(filtered, filtered_eda),
                height=500,
            )
            st.plotly_chart(corr_fig, use_container_width=True)
        else:
            st.info("Select 'All Transactions' in the segment filter to compare Legitimate vs Fraud correlations.")

        heatmap_fig = style_banking_figure(create_correlation_heatmap(filtered), height=660)
        st.plotly_chart(heatmap_fig, use_container_width=True)
