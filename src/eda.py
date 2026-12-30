"""Exploratory Data Analysis (EDA) computation and reporting for FRAUDGUARD AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import BRAND, PATHS
from src.data_loader import CLASS_LABELS, EXPECTED_PCA_FEATURES, TARGET_COLUMN


@dataclass(frozen=True)
class EDAResult:
    """Structured container for computed EDA metrics from the real dataset."""

    dataset_path: str
    n_rows: int
    n_columns: int
    memory_mb: float
    dtypes: dict[str, str]
    dtype_counts: dict[str, int]
    missing_values: dict[str, int]
    total_missing: int
    duplicate_rows: int
    duplicate_pct: float
    duplicate_by_class: dict[str, int]
    class_counts: dict[str, int]
    legitimate_count: int
    fraud_count: int
    fraud_pct: float
    legitimate_pct: float
    imbalance_ratio: float
    statistical_summary: dict[str, dict[str, float]]
    amount_summary: dict[str, dict[str, float]]
    time_summary: dict[str, Any]
    hourly_breakdown: list[dict[str, Any]]
    top_positive_correlations: dict[str, float]
    top_negative_correlations: dict[str, float]
    top_absolute_correlations: dict[str, float]
    elapsed_hourly_breakdown: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the EDA result into a JSON-serializable dictionary."""
        return asdict(self)


def _round_mapping(mapping: dict[str, float | int], digits: int = 4) -> dict[str, float | int]:
    """Round floating-point values in a flat mapping for clean reporting."""
    cleaned: dict[str, float | int] = {}
    for key, value in mapping.items():
        if isinstance(value, (float, np.floating)):
            cleaned[str(key)] = round(float(value), digits)
        else:
            cleaned[str(key)] = int(value)
    return cleaned


def _summarize_series(series: pd.Series) -> dict[str, float]:
    """Compute descriptive statistics for a numeric series."""
    clean = series.dropna()
    if clean.empty:
        return {}
    return {
        "count": float(clean.count()),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std()), 4),
        "min": round(float(clean.min()), 4),
        "q25": round(float(clean.quantile(0.25)), 4),
        "median": round(float(clean.median()), 4),
        "q75": round(float(clean.quantile(0.75)), 4),
        "max": round(float(clean.max()), 4),
        "skewness": round(float(clean.skew()), 4) if len(clean) > 2 else 0.0,
    }


def compute_eda(df: pd.DataFrame, dataset_path: Path | None = None) -> EDAResult:
    """Compute all 10 required EDA analyses strictly from the provided DataFrame."""
    n_rows, n_columns = df.shape
    memory_mb = round(float(df.memory_usage(deep=True).sum() / (1024 ** 2)), 2)

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    dtype_counts = {str(dtype): int(count) for dtype, count in df.dtypes.value_counts().items()}

    missing_series = df.isna().sum()
    missing_values = {col: int(count) for col, count in missing_series.items()}
    total_missing = int(missing_series.sum())

    dup_mask = df.duplicated(keep="first")
    duplicate_rows = int(dup_mask.sum())
    duplicate_pct = round((duplicate_rows / n_rows) * 100.0, 4) if n_rows else 0.0
    duplicate_by_class: dict[str, int] = {}
    if duplicate_rows > 0:
        dup_counts = df.loc[dup_mask, TARGET_COLUMN].value_counts()
        duplicate_by_class = {
            CLASS_LABELS.get(int(cls), str(cls)): int(cnt)
            for cls, cnt in dup_counts.items()
        }

    class_value_counts = df[TARGET_COLUMN].value_counts()
    legitimate_count = int(class_value_counts.get(0, 0))
    fraud_count = int(class_value_counts.get(1, 0))
    fraud_pct = round((fraud_count / n_rows) * 100.0, 4) if n_rows else 0.0
    legitimate_pct = round((legitimate_count / n_rows) * 100.0, 4) if n_rows else 0.0
    imbalance_ratio = round(legitimate_count / fraud_count, 2) if fraud_count > 0 else float("inf")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    statistical_summary = {col: _summarize_series(df[col]) for col in numeric_cols}

    amount_summary = {
        "overall": _summarize_series(df["Amount"]),
        "legitimate": _summarize_series(df.loc[df[TARGET_COLUMN] == 0, "Amount"]),
        "fraudulent": _summarize_series(df.loc[df[TARGET_COLUMN] == 1, "Amount"]),
        "zero_amount_counts": {
            "overall": int((df["Amount"] == 0).sum()),
            "legitimate": int(((df["Amount"] == 0) & (df[TARGET_COLUMN] == 0)).sum()),
            "fraudulent": int(((df["Amount"] == 0) & (df[TARGET_COLUMN] == 1)).sum()),
        },
    }

    time_series = df["Time"].dropna()
    min_time = float(time_series.min()) if not time_series.empty else 0.0
    max_time = float(time_series.max()) if not time_series.empty else 0.0
    hours = ((df["Time"] // 3600) % 24).astype(int)
    hourly_df = (
        pd.DataFrame({"hour": hours, TARGET_COLUMN: df[TARGET_COLUMN]})
        .groupby("hour", as_index=False)
        .agg(
            total_transactions=(TARGET_COLUMN, "count"),
            fraud_transactions=(TARGET_COLUMN, "sum"),
        )
    )
    hourly_df["legitimate_transactions"] = hourly_df["total_transactions"] - hourly_df["fraud_transactions"]
    hourly_df["fraud_rate_pct"] = (
        hourly_df["fraud_transactions"] / hourly_df["total_transactions"].replace(0, np.nan) * 100.0
    ).fillna(0.0).round(4)

    elapsed_hours = (df["Time"] // 3600).astype(int)
    elapsed_df = (
        pd.DataFrame({"elapsed_hour": elapsed_hours, TARGET_COLUMN: df[TARGET_COLUMN]})
        .groupby("elapsed_hour", as_index=False)
        .agg(
            total_transactions=(TARGET_COLUMN, "count"),
            fraud_transactions=(TARGET_COLUMN, "sum"),
        )
    )
    elapsed_df["legitimate_transactions"] = elapsed_df["total_transactions"] - elapsed_df["fraud_transactions"]
    elapsed_df["fraud_rate_pct"] = (
        elapsed_df["fraud_transactions"] / elapsed_df["total_transactions"].replace(0, np.nan) * 100.0
    ).fillna(0.0).round(4)

    time_summary = {
        "min_seconds": round(min_time, 2),
        "max_seconds": round(max_time, 2),
        "duration_hours": round((max_time - min_time) / 3600.0, 2),
        "overall": _summarize_series(df["Time"]),
    }

    corr_with_class = df[numeric_cols].corr(numeric_only=True)[TARGET_COLUMN].drop(labels=[TARGET_COLUMN])
    top_pos = corr_with_class.sort_values(ascending=False).head(10).to_dict()
    top_neg = corr_with_class.sort_values(ascending=True).head(10).to_dict()
    top_abs = corr_with_class.reindex(corr_with_class.abs().sort_values(ascending=False).index).head(12).to_dict()

    return EDAResult(
        dataset_path=str(dataset_path or (PATHS.dataset / "creditcard.csv")),
        n_rows=n_rows,
        n_columns=n_columns,
        memory_mb=memory_mb,
        dtypes=dtypes,
        dtype_counts=dtype_counts,
        missing_values=missing_values,
        total_missing=total_missing,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        duplicate_by_class=duplicate_by_class,
        class_counts={"Legitimate": legitimate_count, "Fraudulent": fraud_count},
        legitimate_count=legitimate_count,
        fraud_count=fraud_count,
        fraud_pct=fraud_pct,
        legitimate_pct=legitimate_pct,
        imbalance_ratio=imbalance_ratio,
        statistical_summary=statistical_summary,
        amount_summary=amount_summary,
        time_summary=time_summary,
        hourly_breakdown=hourly_df.to_dict(orient="records"),
        elapsed_hourly_breakdown=elapsed_df.to_dict(orient="records"),
        top_positive_correlations=_round_mapping(top_pos),
        top_negative_correlations=_round_mapping(top_neg),
        top_absolute_correlations=_round_mapping(top_abs),
    )


def _format_kv_table(headers: tuple[str, str], rows: list[tuple[str, str]]) -> str:
    """Render a clean Markdown two-column table."""
    lines = [f"| {headers[0]} | {headers[1]} |", "| :--- | :--- |"]
    lines.extend(f"| {left} | {right} |" for left, right in rows)
    return "\n".join(lines)


def generate_eda_report(
    eda: EDAResult,
    chart_paths: list[Path] | None = None,
    reports_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write Markdown and JSON EDA reports from computed EDAResult values."""
    output_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "eda_summary.json"
    md_path = output_dir / "eda_report.md"

    json_path.write_text(json.dumps(eda.to_dict(), indent=2), encoding="utf-8")

    amt_legit = eda.amount_summary.get("legitimate", {})
    amt_fraud = eda.amount_summary.get("fraudulent", {})
    amt_all = eda.amount_summary.get("overall", {})
    zeros = eda.amount_summary.get("zero_amount_counts", {})

    peak_hour = max(eda.hourly_breakdown, key=lambda r: r["total_transactions"], default=None)
    highest_fraud_hour = max(eda.hourly_breakdown, key=lambda r: r["fraud_rate_pct"], default=None)

    overview_table = _format_kv_table(
        ("Metric", "Observed Value"),
        [
            ("Dataset Path", f"`{eda.dataset_path}`"),
            ("Rows × Columns", f"{eda.n_rows:,} × {eda.n_columns}"),
            ("Memory Footprint", f"{eda.memory_mb:.2f} MB"),
            ("Data Types", ", ".join(f"{k}: {v}" for k, v in eda.dtype_counts.items())),
            ("Total Missing Values", f"{eda.total_missing:,}"),
            ("Duplicate Rows", f"{eda.duplicate_rows:,} ({eda.duplicate_pct:.4f}%)"),
            ("Legitimate Transactions (Class = 0)", f"{eda.legitimate_count:,} ({eda.legitimate_pct:.4f}%)"),
            ("Fraudulent Transactions (Class = 1)", f"{eda.fraud_count:,} ({eda.fraud_pct:.4f}%)"),
            ("Class Imbalance Ratio", f"{eda.imbalance_ratio:,.2f} : 1"),
        ],
    )

    amount_table = (
        "| Segment | Mean | Median | Std Dev | Min | Max | Zero-Amount Tx |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"| All Transactions | {amt_all.get('mean', 0):,.2f} | {amt_all.get('median', 0):,.2f} | "
        f"{amt_all.get('std', 0):,.2f} | {amt_all.get('min', 0):,.2f} | {amt_all.get('max', 0):,.2f} | "
        f"{zeros.get('overall', 0):,} |\n"
        f"| Legitimate (0) | {amt_legit.get('mean', 0):,.2f} | {amt_legit.get('median', 0):,.2f} | "
        f"{amt_legit.get('std', 0):,.2f} | {amt_legit.get('min', 0):,.2f} | {amt_legit.get('max', 0):,.2f} | "
        f"{zeros.get('legitimate', 0):,} |\n"
        f"| Fraudulent (1) | {amt_fraud.get('mean', 0):,.2f} | {amt_fraud.get('median', 0):,.2f} | "
        f"{amt_fraud.get('std', 0):,.2f} | {amt_fraud.get('min', 0):,.2f} | {amt_fraud.get('max', 0):,.2f} | "
        f"{zeros.get('fraudulent', 0):,} |"
    )

    corr_rows = [
        (f"`{feat}`", f"{val:+.4f}")
        for feat, val in eda.top_absolute_correlations.items()
    ]
    corr_table = _format_kv_table(("Feature", "Pearson r with Class"), corr_rows)

    pca_cols_present = [col for col in EXPECTED_PCA_FEATURES if col in eda.statistical_summary]
    chart_lines = (
        "\n".join(f"- `{path.name}`" for path in chart_paths)
        if chart_paths
        else "- None generated"
    )

    peak_vol_text = (
        f"Hour `{int(peak_hour['hour']):02d}:00` ({int(peak_hour['total_transactions']):,} transactions)"
        if peak_hour
        else "N/A"
    )
    peak_fraud_text = (
        f"Hour `{int(highest_fraud_hour['hour']):02d}:00` ({highest_fraud_hour['fraud_rate_pct']:.4f}% fraud rate)"
        if highest_fraud_hour
        else "N/A"
    )

    report_content = f"""# {BRAND.name} — Exploratory Data Analysis Report

**System:** {BRAND.subtitle}

---

## 1. Dataset Overview & Integrity

{overview_table}

- **PCA Features Present:** {len(pca_cols_present)} (`V1`–`V28`)
- **Duplicate Breakdown by Class:** {eda.duplicate_by_class if eda.duplicate_by_class else "None"}

---

## 2. Class Distribution & Imbalance Assessment

- **Legitimate (`Class = 0`):** {eda.legitimate_count:,} transactions ({eda.legitimate_pct:.4f}%)
- **Fraudulent (`Class = 1`):** {eda.fraud_count:,} transactions ({eda.fraud_pct:.4f}%)
- **Imbalance Ratio:** `{eda.imbalance_ratio:,.2f} : 1` (Legitimate : Fraudulent)
- **Modeling Implication:** Extreme class imbalance requires stratified splitting, PR-AUC / F1 / Recall-focused evaluation rather than raw accuracy, and imbalance-aware training strategies (e.g., class weighting or resampling inside cross-validation).

---

## 3. Transaction Amount Analysis

{amount_table}

- **Skewness (Overall Amount):** {amt_all.get('skewness', 0):.4f}

---

## 4. Transaction Time Analysis

- **Observed Span:** {eda.time_summary['min_seconds']:,.0f}s to {eda.time_summary['max_seconds']:,.0f}s ({eda.time_summary['duration_hours']:.2f} hours)
- **Peak Transaction Volume Hour:** {peak_vol_text}
- **Highest Fraud Rate Hour:** {peak_fraud_text}

---

## 5. Top Feature Correlations with Fraud (`Class`)

{corr_table}

---

## 6. Generated Interactive Visualizations

Saved inside `outputs/charts/`:

{chart_lines}
"""
    md_path.write_text(report_content, encoding="utf-8")
    return md_path, json_path
