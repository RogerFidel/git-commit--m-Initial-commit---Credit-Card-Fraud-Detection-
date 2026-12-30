"""Interactive Plotly visualization suite styled with the FRAUDGUARD AI palette."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import BRAND, PATHS
from src.data_loader import TARGET_COLUMN
from src.eda import EDAResult

PALETTE = BRAND.palette
CARD_BORDER = "#1E293B"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
MUTED_TEXT = "#94A3B8"


def apply_brand_layout(
    fig: go.Figure,
    title: str,
    subtitle: str | None = None,
    height: int = 560,
) -> go.Figure:
    """Apply consistent FRAUDGUARD AI typography, backgrounds, and grid styling."""
    full_title = (
        f"<b>{title}</b><br><span style='font-size:12px;color:{MUTED_TEXT}'>{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )
    fig.update_layout(
        title={"text": full_title, "x": 0.03, "xanchor": "left", "font": {"size": 19, "color": PALETTE.soft_white}},
        paper_bgcolor=PALETTE.deep_navy,
        plot_bgcolor=PALETTE.midnight_blue,
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "color": PALETTE.soft_white, "size": 12},
        height=height,
        margin={"l": 70, "r": 45, "t": 95, "b": 65},
        legend={
            "bgcolor": "rgba(16, 26, 48, 0.85)",
            "bordercolor": CARD_BORDER,
            "borderwidth": 1,
            "font": {"color": PALETTE.soft_white},
        },
        hoverlabel={
            "bgcolor": PALETTE.deep_navy,
            "bordercolor": PALETTE.electric_blue,
            "font": {"color": PALETTE.soft_white},
        },
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=CARD_BORDER)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=CARD_BORDER)
    return fig


_apply_brand_layout = apply_brand_layout


def create_fraud_donut_chart(eda: EDAResult) -> go.Figure:
    """Create the Fraud vs Legitimate donut chart."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Legitimate (0)", "Fraudulent (1)"],
                values=[eda.legitimate_count, eda.fraud_count],
                hole=0.62,
                marker={
                    "colors": [PALETTE.success_green, PALETTE.alert_red],
                    "line": {"color": PALETTE.deep_navy, "width": 3},
                },
                textinfo="label+percent",
                textfont={"color": PALETTE.soft_white, "size": 13},
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                pull=[0, 0.06],
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{eda.n_rows:,}</b><br><span style='font-size:12px;color:{MUTED_TEXT}'>Total Transactions</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 20, "color": PALETTE.soft_white},
    )
    return _apply_brand_layout(
        fig,
        "Fraud vs Legitimate Class Composition",
        f"FRAUDGUARD AI · Fraud Share: {eda.fraud_pct:.4f}% ({eda.fraud_count:,} cases)",
    )


def create_transaction_distribution_bar_chart(eda: EDAResult) -> go.Figure:
    """Create the Transaction Distribution bar chart with readable imbalance scaling."""
    labels = ["Legitimate (Class = 0)", "Fraudulent (Class = 1)"]
    counts = [eda.legitimate_count, eda.fraud_count]
    percentages = [eda.legitimate_pct, eda.fraud_pct]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker={
                    "color": [PALETTE.electric_blue, PALETTE.alert_red],
                    "line": {"color": PALETTE.cyan, "width": 1.2},
                },
                text=[f"{cnt:,}<br>({pct:.4f}%)" for cnt, pct in zip(counts, percentages)],
                textposition="outside",
                textfont={"color": PALETTE.soft_white, "size": 13},
                hovertemplate="<b>%{x}</b><br>Transactions: %{y:,}<extra></extra>",
                width=0.48,
            )
        ]
    )
    fig.update_yaxes(type="log", title_text="Transaction Count (Log Scale)")
    fig.update_xaxes(title_text="Transaction Class")
    return _apply_brand_layout(
        fig,
        "Transaction Class Distribution (Log Scale)",
        f"Imbalance Ratio: {eda.imbalance_ratio:,.2f} Legitimate per 1 Fraudulent Transaction",
    )


def create_amount_histogram(df: pd.DataFrame) -> go.Figure:
    """Create an overlaid Transaction Amount distribution histogram by class."""
    legit_log = np.log10(df.loc[df[TARGET_COLUMN] == 0, "Amount"].clip(lower=0) + 1.0)
    fraud_log = np.log10(df.loc[df[TARGET_COLUMN] == 1, "Amount"].clip(lower=0) + 1.0)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=legit_log,
            name="Legitimate (0)",
            histnorm="probability density",
            nbinsx=50,
            marker={"color": PALETTE.electric_blue, "opacity": 0.65},
            hovertemplate="log10(Amount+1): %{x:.2f}<br>Density: %{y:.4f}<extra>Legitimate</extra>",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=fraud_log,
            name="Fraudulent (1)",
            histnorm="probability density",
            nbinsx=50,
            marker={"color": PALETTE.alert_red, "opacity": 0.72},
            hovertemplate="log10(Amount+1): %{x:.2f}<br>Density: %{y:.4f}<extra>Fraudulent</extra>",
        )
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(
        title_text="log10(Transaction Amount + 1)",
        tickvals=[0, 1, 2, 3, 4],
        ticktext=["$0", "$9", "$99", "$999", "$9,999"],
    )
    fig.update_yaxes(title_text="Probability Density")
    return _apply_brand_layout(
        fig,
        "Transaction Amount Distribution by Class",
        "Normalized density on log10(Amount + 1) scale for direct Legitimate vs Fraud comparison",
    )


def create_fraud_percentage_indicator(eda: EDAResult) -> go.Figure:
    """Create a KPI & Gauge Indicator chart for Fraud Percentage."""
    gauge_max = max(1.0, round(eda.fraud_pct * 3.0, 2))
    fig = go.Figure()
    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=eda.fraud_pct,
            number={"suffix": "%", "valueformat": ".4f", "font": {"size": 42, "color": PALETTE.soft_white}},
            title={"text": "<b>Fraudulent Transaction Rate</b>", "font": {"size": 16, "color": PALETTE.cyan}},
            delta={
                "reference": 0.0,
                "increasing": {"color": PALETTE.alert_red},
                "valueformat": ".4f",
                "suffix": "%",
            },
            gauge={
                "axis": {"range": [0, gauge_max], "tickcolor": PALETTE.soft_white},
                "bar": {"color": PALETTE.alert_red},
                "bgcolor": PALETTE.deep_navy,
                "borderwidth": 1,
                "bordercolor": CARD_BORDER,
                "steps": [
                    {"range": [0, gauge_max * 0.35], "color": "rgba(16, 185, 129, 0.25)"},
                    {"range": [gauge_max * 0.35, gauge_max * 0.7], "color": "rgba(59, 130, 246, 0.25)"},
                    {"range": [gauge_max * 0.7, gauge_max], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {"line": {"color": PALETTE.cyan, "width": 3}, "thickness": 0.8, "value": eda.fraud_pct},
            },
            domain={"x": [0.05, 0.58], "y": [0.1, 0.9]},
        )
    )
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=eda.fraud_count,
            number={"valueformat": ",", "font": {"size": 40, "color": PALETTE.alert_red}},
            title={"text": "<b>Confirmed Fraud Cases</b>", "font": {"size": 14, "color": MUTED_TEXT}},
            domain={"x": [0.64, 0.96], "y": [0.55, 0.9]},
        )
    )
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=eda.imbalance_ratio,
            number={"valueformat": ",.2f", "suffix": " : 1", "font": {"size": 34, "color": PALETTE.cyan}},
            title={"text": "<b>Legitimate : Fraud Ratio</b>", "font": {"size": 14, "color": MUTED_TEXT}},
            domain={"x": [0.64, 0.96], "y": [0.12, 0.45]},
        )
    )
    return _apply_brand_layout(
        fig,
        "Fraud Percentage & Imbalance Indicator",
        f"Evaluated across {eda.n_rows:,} actual transactions",
        height=460,
    )


def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Create an interactive Pearson correlation heatmap across all numeric features."""
    corr = df.select_dtypes(include=[np.number]).corr(numeric_only=True)
    colorscale = [
        [0.0, PALETTE.alert_red],
        [0.5, PALETTE.midnight_blue],
        [1.0, PALETTE.cyan],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale=colorscale,
            zmid=0.0,
            zmin=-1.0,
            zmax=1.0,
            colorbar={"title": "Pearson r", "tickfont": {"color": PALETTE.soft_white}},
            hovertemplate="X: %{x}<br>Y: %{y}<br>Correlation: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_brand_layout(
        fig,
        "Feature Correlation Heatmap",
        "Pearson correlation matrix across Time, V1–V28, Amount, and Class",
        height=760,
    )


def create_time_analysis_chart(eda: EDAResult) -> go.Figure:
    """Create hourly transaction volume and fraud-rate analysis charts."""
    hourly = pd.DataFrame(eda.hourly_breakdown)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Hourly Transaction Volume (Legitimate vs Fraudulent)",
            "Hourly Fraud Rate (%)",
        ),
    )

    if not hourly.empty:
        fig.add_trace(
            go.Bar(
                x=hourly["hour"],
                y=hourly["legitimate_transactions"],
                name="Legitimate (0)",
                marker={"color": PALETTE.electric_blue, "opacity": 0.85},
                hovertemplate="Hour %{x:02d}:00<br>Legitimate: %{y:,}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=hourly["hour"],
                y=hourly["fraud_transactions"],
                name="Fraudulent (1)",
                marker={"color": PALETTE.alert_red},
                hovertemplate="Hour %{x:02d}:00<br>Fraudulent: %{y:,}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=hourly["hour"],
                y=hourly["fraud_rate_pct"],
                name="Fraud Rate (%)",
                mode="lines+markers",
                line={"color": PALETTE.cyan, "width": 2.5},
                marker={"color": PALETTE.alert_red, "size": 7},
                hovertemplate="Hour %{x:02d}:00<br>Fraud Rate: %{y:.4f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(barmode="stack")
    fig.update_xaxes(
        title_text=f"Hour of Day Cycle (00–23h, Folded Across {eda.time_summary['duration_hours']:.1f}h Span)",
        dtick=2,
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Transactions", row=1, col=1)
    fig.update_yaxes(title_text="Fraud Rate (%)", row=2, col=1)
    return _apply_brand_layout(
        fig,
        "Transaction Time & Temporal Fraud Risk Analysis",
        f"Total span: {eda.time_summary['duration_hours']:.2f} hours · Aggregated by hour-of-day (Time mod 24h)",
        height=680,
    )


def create_amount_and_correlation_analysis_chart(df: pd.DataFrame, eda: EDAResult) -> go.Figure:
    """Create Transaction Amount boxplot by class alongside Top Class Correlations."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.45, 0.55],
        horizontal_spacing=0.12,
        subplot_titles=(
            "Transaction Amount by Class (Log Y-Axis)",
            "Top Features Correlated with Fraud (Class)",
        ),
    )

    for cls, label, color in (
        (0, "Legitimate (0)", PALETTE.success_green),
        (1, "Fraudulent (1)", PALETTE.alert_red),
    ):
        amounts = df.loc[df[TARGET_COLUMN] == cls, "Amount"].clip(lower=0.01)
        fig.add_trace(
            go.Box(
                y=amounts,
                name=label,
                marker={"color": color},
                boxmean=True,
                hovertemplate=f"<b>{label}</b><br>Amount: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    corr_items = list(eda.top_absolute_correlations.items())
    corr_items.reverse()
    features = [item[0] for item in corr_items]
    values = [item[1] for item in corr_items]
    bar_colors = [PALETTE.cyan if val >= 0 else PALETTE.alert_red for val in values]

    fig.add_trace(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            name="Correlation with Class",
            marker={"color": bar_colors},
            text=[f"{val:+.4f}" for val in values],
            textposition="outside",
            hovertemplate="Feature: %{y}<br>Pearson r: %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(type="log", title_text="Amount (USD, Log Scale)", row=1, col=1)
    fig.update_xaxes(title_text="Pearson Correlation (r)", row=1, col=2)
    return _apply_brand_layout(
        fig,
        "Transaction Amount & Feature Correlation Analysis",
        "Comparing monetary spread and strongest linear fraud indicators",
        height=580,
    )


def generate_all_eda_charts(
    df: pd.DataFrame,
    eda: EDAResult,
    charts_dir: Path | None = None,
) -> list[Path]:
    """Generate and save all required Phase 2 Plotly charts as interactive HTML files."""
    output_dir = Path(charts_dir) if charts_dir is not None else PATHS.charts
    output_dir.mkdir(parents=True, exist_ok=True)

    chart_specs: list[tuple[str, go.Figure]] = [
        ("fraud_vs_legitimate_donut.html", create_fraud_donut_chart(eda)),
        ("transaction_distribution_bar.html", create_transaction_distribution_bar_chart(eda)),
        ("transaction_amount_histogram.html", create_amount_histogram(df)),
        ("fraud_percentage_indicator.html", create_fraud_percentage_indicator(eda)),
        ("feature_correlation_heatmap.html", create_correlation_heatmap(df)),
        ("transaction_time_analysis.html", create_time_analysis_chart(eda)),
        ("transaction_amount_and_correlation_analysis.html", create_amount_and_correlation_analysis_chart(df, eda)),
    ]

    saved_paths: list[Path] = []
    for filename, figure in chart_specs:
        target = output_dir / filename
        figure.write_html(target, include_plotlyjs="cdn", full_html=True)
        saved_paths.append(target)

    return saved_paths
