"""Banking-grade Plotly styling and custom chart builders for the redesigned UI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.eda import EDAResult

BANK_COLORS = {
    "bg": "#F4F7FB",
    "sidebar": "#101D35",
    "primary": "#2563EB",
    "secondary": "#0D9488",
    "card": "#FFFFFF",
    "plot_bg": "#F8FAFC",
    "text": "#172554",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "success": "#16A34A",
    "warning": "#F59E0B",
    "danger": "#DC2626",
}

BANK_MODEL_PALETTE: dict[str, str] = {
    "random_forest_smote": "#2563EB",
    "lightgbm_smote": "#0D9488",
    "xgboost_smote": "#7C3AED",
    "decision_tree_smote": "#F59E0B",
    "isolation_forest": "#0284C7",
    "logistic_regression_smote": "#DC2626",
}


def style_banking_figure(
    fig: go.Figure,
    title: str | None = None,
    subtitle: str | None = None,
    height: int | None = None,
) -> go.Figure:
    """Restyle any Plotly figure to match the crisp white enterprise banking cards."""
    layout_updates: dict[str, Any] = {
        "paper_bgcolor": BANK_COLORS["card"],
        "plot_bgcolor": BANK_COLORS["plot_bg"],
        "font": {
            "family": "Plus Jakarta Sans, Inter, Segoe UI, sans-serif",
            "color": BANK_COLORS["text"],
            "size": 12,
        },
        "legend": {
            "bgcolor": "rgba(255, 255, 255, 0.92)",
            "bordercolor": BANK_COLORS["grid"],
            "borderwidth": 1,
            "font": {"color": BANK_COLORS["text"], "size": 11.5},
        },
        "hoverlabel": {
            "bgcolor": BANK_COLORS["sidebar"],
            "bordercolor": BANK_COLORS["primary"],
            "font": {"color": "#FFFFFF"},
        },
        "margin": {"l": 56, "r": 32, "t": 78 if title else 44, "b": 52},
    }
    if title:
        full_title = (
            f"<b>{title}</b><br><span style='font-size:12px;color:{BANK_COLORS['muted']}'>{subtitle}</span>"
            if subtitle
            else f"<b>{title}</b>"
        )
        layout_updates["title"] = {
            "text": full_title,
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 16, "color": BANK_COLORS["text"]},
        }
    if height is not None:
        layout_updates["height"] = height

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        gridcolor=BANK_COLORS["grid"],
        zerolinecolor=BANK_COLORS["grid"],
        linecolor=BANK_COLORS["grid"],
        tickfont={"color": BANK_COLORS["muted"]},
        title_font={"color": BANK_COLORS["text"]},
    )
    fig.update_yaxes(
        gridcolor=BANK_COLORS["grid"],
        zerolinecolor=BANK_COLORS["grid"],
        linecolor=BANK_COLORS["grid"],
        tickfont={"color": BANK_COLORS["muted"]},
        title_font={"color": BANK_COLORS["text"]},
    )
    return fig


def build_hourly_risk_combo_chart(eda: EDAResult) -> go.Figure:
    """Dual-axis combo chart showing 24h transaction volume vs. fraud rate (%) spike."""
    hourly = pd.DataFrame(eda.hourly_breakdown)
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if not hourly.empty:
        fig.add_trace(
            go.Bar(
                x=hourly["hour"],
                y=hourly["total_transactions"],
                name="Total Volume",
                marker={"color": "rgba(37, 99, 235, 0.22)", "line": {"color": BANK_COLORS["primary"], "width": 1}},
                hovertemplate="Hour %{x:02d}:00<br>Transactions: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=hourly["hour"],
                y=hourly["fraud_rate_pct"],
                name="Fraud Rate (%)",
                mode="lines+markers",
                line={"color": BANK_COLORS["danger"], "width": 2.8, "shape": "spline"},
                marker={"size": 7, "color": BANK_COLORS["danger"], "line": {"color": "#FFFFFF", "width": 1.5}},
                fill="tozeroy",
                fillcolor="rgba(220, 38, 38, 0.08)",
                hovertemplate="Hour %{x:02d}:00<br>Fraud Rate: %{y:.4f}%<extra></extra>",
            ),
            secondary_y=True,
        )

    fig.update_xaxes(title_text="Hour of Day Cycle (00–23h, 2-Day Aggregate)", dtick=2)
    fig.update_yaxes(title_text="Transaction Volume", secondary_y=False)
    fig.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, showgrid=False)
    styled = style_banking_figure(
        fig,
        f"24-Hour Cycle Volume & Fraud Risk ({eda.time_summary['duration_hours']:.0f}h Folded)",
        f"{eda.time_summary['duration_hours']:.1f}h window aggregated by hour-of-day (Time mod 24h) · n = {eda.n_rows:,}",
        height=390,
    )
    styled.update_layout(
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
        margin={"r": 62, "b": 78},
    )
    return styled


def build_elapsed_48h_chart(eda: EDAResult) -> go.Figure:
    """Continuous elapsed-hour timeline across the full multi-day dataset window."""
    elapsed = pd.DataFrame(eda.elapsed_hourly_breakdown or [])
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if not elapsed.empty:
        fig.add_trace(
            go.Bar(
                x=elapsed["elapsed_hour"],
                y=elapsed["total_transactions"],
                name="Hourly Volume",
                marker={"color": "rgba(13, 148, 136, 0.25)", "line": {"color": BANK_COLORS["secondary"], "width": 1}},
                hovertemplate="Elapsed Hour %{x}h<br>Transactions: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=elapsed["elapsed_hour"],
                y=elapsed["fraud_rate_pct"],
                name="Fraud Rate (%)",
                mode="lines+markers",
                line={"color": BANK_COLORS["danger"], "width": 2.4},
                marker={"size": 5, "color": BANK_COLORS["danger"]},
                hovertemplate="Elapsed Hour %{x}h<br>Fraud Rate: %{y:.4f}%<extra></extra>",
            ),
            secondary_y=True,
        )

    fig.update_xaxes(title_text=f"Elapsed Hours Since First Transaction (0–{int(eda.time_summary['duration_hours'])}h)", dtick=4)
    fig.update_yaxes(title_text="Transaction Volume", secondary_y=False)
    fig.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, showgrid=False)
    styled = style_banking_figure(
        fig,
        f"Continuous {eda.time_summary['duration_hours']:.1f}-Hour Transaction & Fraud Timeline",
        "Unfolded chronological sequence across Day 1 (0–23h) and Day 2 (24–47h)",
        height=400,
    )
    styled.update_layout(
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
        margin={"r": 62, "b": 78},
    )
    return styled


def build_composition_ring_chart(eda: EDAResult) -> go.Figure:
    """Clean white banking donut showing legitimate vs fraudulent share."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Legitimate (0)", "Fraudulent (1)"],
                values=[eda.legitimate_count, eda.fraud_count],
                hole=0.68,
                marker={
                    "colors": [BANK_COLORS["secondary"], BANK_COLORS["danger"]],
                    "line": {"color": "#FFFFFF", "width": 3},
                },
                textinfo="percent",
                textfont={"size": 12, "color": BANK_COLORS["text"]},
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=(
            f"<b style='font-size:18px;color:{BANK_COLORS['text']}'>{eda.imbalance_ratio:,.1f}:1</b>"
            f"<br><span style='font-size:11px;color:{BANK_COLORS['muted']}'>Imbalance Ratio</span>"
        ),
        x=0.5,
        y=0.5,
        showarrow=False,
    )
    return style_banking_figure(
        fig,
        "Class Composition",
        f"{eda.fraud_count:,} fraud alerts in {eda.n_rows:,} records",
        height=390,
    )


def build_model_leaderboard_chart(comparison_data: dict[str, Any]) -> go.Figure:
    """Horizontal PR-AUC and F1-Score ranking across all trained models."""
    models = list(comparison_data.get("models", {}).values())
    models_sorted = sorted(models, key=lambda m: float(m.get("pr_auc") or 0.0))

    names = [m["model_name"] for m in models_sorted]
    pr_aucs = [float(m.get("pr_auc") or 0.0) for m in models_sorted]
    f1s = [float(m.get("f1_score") or 0.0) for m in models_sorted]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=names,
            x=pr_aucs,
            name="PR-AUC",
            orientation="h",
            marker={"color": BANK_COLORS["primary"]},
            text=[f"{v:.4f}" for v in pr_aucs],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=names,
            x=f1s,
            name="F1-Score",
            orientation="h",
            marker={"color": BANK_COLORS["secondary"]},
            text=[f"{v:.4f}" for v in f1s],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Score (0.0 – 1.0)", range=[0.0, 1.15])
    return style_banking_figure(
        fig,
        "Model Leaderboard (PR-AUC & F1-Score)",
        "Ranked on identical untouched test transactions",
        height=370,
    )


def build_smote_comparison_plotly(prep_info: dict[str, Any]) -> go.Figure:
    """Interactive Before vs After SMOTE class balance visualization."""
    before = prep_info.get("train_before_smote", {})
    after = prep_info.get("train_after_smote", {})
    test_dist = prep_info.get("test_distribution", {})

    stages = ["Train Before SMOTE", "Train After SMOTE", "Untouched Test Split"]
    legit_vals = [before.get("legitimate", 0), after.get("legitimate", 0), test_dist.get("legitimate", 0)]
    fraud_vals = [before.get("fraudulent", 0), after.get("fraudulent", 0), test_dist.get("fraudulent", 0)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=stages,
            y=legit_vals,
            name="Legitimate (0)",
            marker={"color": BANK_COLORS["primary"]},
            text=[f"{v:,}" for v in legit_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=stages,
            y=fraud_vals,
            name="Fraudulent (1)",
            marker={"color": BANK_COLORS["danger"]},
            text=[f"{v:,}" for v in fraud_vals],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Transaction Count")
    return style_banking_figure(
        fig,
        "SMOTE Resampling vs. Untouched Test Split",
        "Synthetic oversampling is isolated strictly to supervised training data",
        height=400,
    )


def build_risk_tier_breakdown_chart(results_df: pd.DataFrame) -> go.Figure:
    """Horizontal risk-tier summary bar for batch prediction result panels."""
    tiers = ["Critical", "High Risk", "Elevated", "Low"]
    tier_colors = [
        BANK_COLORS["danger"],
        "#EA580C",
        BANK_COLORS["warning"],
        BANK_COLORS["success"],
    ]
    counts = [int((results_df["Risk_Tier"] == tier).sum()) for tier in tiers]

    fig = go.Figure(
        data=[
            go.Bar(
                x=tiers,
                y=counts,
                marker={"color": tier_colors},
                text=[f"{c:,}" for c in counts],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Transactions: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(title_text="Records")
    return style_banking_figure(
        fig,
        "Predicted Risk Tier Breakdown",
        "Transaction volume across operational alert tiers",
        height=330,
    )
