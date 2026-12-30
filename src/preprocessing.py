"""Data preprocessing, leakage-safe splitting, and SMOTE handling for FRAUDGUARD AI.

Architectural separation rule:
- Supervised benchmark models consume SMOTE-resampled training data
  (``X_train_smote``, ``y_train_smote``).
- Unsupervised anomaly detection (Isolation Forest) consumes the original,
  unresampled scaled training feature matrix (``X_train_unsupervised``) so real
  anomaly prevalence is preserved.
- ``X_test_scaled`` and ``y_test`` are never resampled and are transformed strictly
  with statistics fitted on ``X_train``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from imblearn.over_sampling import SMOTE
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import BRAND, PATHS
from src.data_loader import EXPECTED_PCA_FEATURES, TARGET_COLUMN

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURE_COLUMNS: tuple[str, ...] = ("Time", *EXPECTED_PCA_FEATURES, "Amount")
SCALED_COLUMNS: tuple[str, ...] = ("Time", "Amount")


@dataclass(frozen=True)
class ClassDistribution:
    """Class counts, percentages, and imbalance ratio for a label vector."""

    total: int
    legitimate: int
    fraudulent: int
    legitimate_pct: float
    fraudulent_pct: float
    imbalance_ratio: float


@dataclass(frozen=True)
class PreprocessingMetadata:
    """Serializable audit trail of all Phase 3 preprocessing steps."""

    dataset_path: str
    raw_rows: int
    raw_columns: int
    missing_values_total: int
    missing_target_rows_dropped: int
    duplicate_rows_detected: int
    duplicate_by_class: dict[str, int]
    duplicates_removed: bool
    cleaned_rows: int
    test_size: float
    random_state: int
    scaler_type: str
    scaled_columns: list[str]
    passthrough_columns: list[str]
    smote_applied_to: str
    unsupervised_branch_note: str
    original_distribution: ClassDistribution
    train_before_smote: ClassDistribution
    train_after_smote: ClassDistribution
    test_distribution: ClassDistribution
    imbalance_explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass
class PreprocessedData:
    """Container holding separated supervised (SMOTE) and unsupervised datasets."""

    X_train_unsupervised: pd.DataFrame
    y_train_original: pd.Series
    X_train_smote: pd.DataFrame
    y_train_smote: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    imputer: SimpleImputer
    scaler: ColumnTransformer
    smote: SMOTE
    metadata: PreprocessingMetadata


IMBALANCE_EXPLANATION = (
    "Credit card fraud is inherently rare because the vast majority of payment card "
    "transactions represent legitimate everyday commerce, while compromised cards are "
    "rapidly flagged and deactivated once reported. As a result, fraudulent activity "
    "typically accounts for well under 1% of transaction volume, creating severe class "
    "imbalance that biases standard supervised classifiers toward the majority class."
)


def summarize_class_distribution(y: pd.Series) -> ClassDistribution:
    """Compute exact class counts, percentages, and Legitimate:Fraud ratio."""
    counts = y.value_counts()
    total = int(len(y))
    legit = int(counts.get(0, 0))
    fraud = int(counts.get(1, 0))
    legit_pct = round((legit / total) * 100.0, 4) if total else 0.0
    fraud_pct = round((fraud / total) * 100.0, 4) if total else 0.0
    ratio = round(legit / fraud, 2) if fraud > 0 else float("inf")
    return ClassDistribution(
        total=total,
        legitimate=legit,
        fraudulent=fraud,
        legitimate_pct=legit_pct,
        fraudulent_pct=fraud_pct,
        imbalance_ratio=ratio,
    )


def _clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean target nulls and optionally deduplicate before train-test splitting.

    Removing exact duplicate records prior to splitting prevents identical rows
    from leaking across train and test partitions.
    """
    raw_rows, raw_columns = df.shape
    missing_values_total = int(df.isna().sum().sum())

    target_missing_mask = df[TARGET_COLUMN].isna()
    missing_target_rows_dropped = int(target_missing_mask.sum())
    cleaned = df.loc[~target_missing_mask].copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    dup_mask = cleaned.duplicated(keep="first")
    duplicate_rows_detected = int(dup_mask.sum())
    dup_by_class: dict[str, int] = {}
    if duplicate_rows_detected > 0:
        dup_counts = cleaned.loc[dup_mask, TARGET_COLUMN].value_counts()
        dup_by_class = {
            ("Legitimate" if int(k) == 0 else "Fraudulent"): int(v)
            for k, v in dup_counts.items()
        }

    if drop_duplicates and duplicate_rows_detected > 0:
        cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows,
        "raw_columns": raw_columns,
        "missing_values_total": missing_values_total,
        "missing_target_rows_dropped": missing_target_rows_dropped,
        "duplicate_rows_detected": duplicate_rows_detected,
        "duplicate_by_class": dup_by_class,
        "duplicates_removed": drop_duplicates,
        "cleaned_rows": int(len(cleaned)),
    }
    return cleaned, stats


def _build_scaler(feature_columns: tuple[str, ...] = FEATURE_COLUMNS) -> ColumnTransformer:
    """Create a leakage-safe ColumnTransformer scaling only Time and Amount."""
    passthrough = [col for col in feature_columns if col not in SCALED_COLUMNS]
    return ColumnTransformer(
        transformers=[
            ("robust_time_amount", RobustScaler(), list(SCALED_COLUMNS)),
            ("pca_passthrough", "passthrough", passthrough),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def preprocess_credit_card_data(
    df: pd.DataFrame,
    dataset_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    drop_duplicates: bool = True,
    smote_sampling_strategy: float | str = "auto",
) -> PreprocessedData:
    """Execute leakage-free cleaning, stratified splitting, scaling, and SMOTE.

    Sequence to guarantee zero data leakage:
      1. Clean missing targets and optionally drop exact duplicates.
      2. Separate features (X) and target (y).
      3. Perform stratified train-test split BEFORE fitting imputer, scaler, or SMOTE.
      4. Fit SimpleImputer (median) and RobustScaler ONLY on X_train; transform X_train and X_test.
      5. Keep X_train_scaled intact as X_train_unsupervised for Isolation Forest.
      6. Apply SMOTE ONLY to (X_train_scaled, y_train) for supervised benchmark training.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    cleaned_df, clean_stats = _clean_dataframe(df, drop_duplicates=drop_duplicates)

    X = cleaned_df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = cleaned_df[TARGET_COLUMN].copy()

    original_dist = summarize_class_distribution(y)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train_raw),
        columns=list(FEATURE_COLUMNS),
        index=X_train_raw.index,
    )
    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test_raw),
        columns=list(FEATURE_COLUMNS),
        index=X_test_raw.index,
    )

    scaler = _build_scaler(FEATURE_COLUMNS)
    ordered_cols = [*SCALED_COLUMNS, *[c for c in FEATURE_COLUMNS if c not in SCALED_COLUMNS]]

    X_train_scaled_arr = scaler.fit_transform(X_train_imputed)
    X_test_scaled_arr = scaler.transform(X_test_imputed)

    X_train_scaled = pd.DataFrame(
        X_train_scaled_arr,
        columns=ordered_cols,
        index=X_train_imputed.index,
    ).loc[:, list(FEATURE_COLUMNS)]
    X_test_scaled = pd.DataFrame(
        X_test_scaled_arr,
        columns=ordered_cols,
        index=X_test_imputed.index,
    ).loc[:, list(FEATURE_COLUMNS)]

    train_before_smote = summarize_class_distribution(y_train)
    test_dist = summarize_class_distribution(y_test)

    minority_count = int((y_train == 1).sum())
    if minority_count < 2:
        raise ValueError(
            "SMOTE requires at least 2 minority-class samples in the training split; "
            f"found {minority_count}."
        )
    k_neighbors = min(5, minority_count - 1)
    smote = SMOTE(
        sampling_strategy=smote_sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X_train_smote_arr, y_train_smote_arr = smote.fit_resample(X_train_scaled, y_train)
    X_train_smote = pd.DataFrame(X_train_smote_arr, columns=list(FEATURE_COLUMNS))
    y_train_smote = pd.Series(y_train_smote_arr, name=TARGET_COLUMN)

    train_after_smote = summarize_class_distribution(y_train_smote)

    metadata = PreprocessingMetadata(
        dataset_path=str(dataset_path or (PATHS.dataset / "creditcard.csv")),
        raw_rows=clean_stats["raw_rows"],
        raw_columns=clean_stats["raw_columns"],
        missing_values_total=clean_stats["missing_values_total"],
        missing_target_rows_dropped=clean_stats["missing_target_rows_dropped"],
        duplicate_rows_detected=clean_stats["duplicate_rows_detected"],
        duplicate_by_class=clean_stats["duplicate_by_class"],
        duplicates_removed=clean_stats["duplicates_removed"],
        cleaned_rows=clean_stats["cleaned_rows"],
        test_size=test_size,
        random_state=random_state,
        scaler_type="RobustScaler",
        scaled_columns=list(SCALED_COLUMNS),
        passthrough_columns=list(EXPECTED_PCA_FEATURES),
        smote_applied_to="Supervised training split only (X_train_smote, y_train_smote)",
        unsupervised_branch_note=(
            "Isolation Forest uses unresampled scaled training data "
            "(X_train_unsupervised) to preserve true anomaly prevalence."
        ),
        original_distribution=original_dist,
        train_before_smote=train_before_smote,
        train_after_smote=train_after_smote,
        test_distribution=test_dist,
        imbalance_explanation=IMBALANCE_EXPLANATION,
    )

    return PreprocessedData(
        X_train_unsupervised=X_train_scaled,
        y_train_original=y_train,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
        X_test=X_test_scaled,
        y_test=y_test,
        imputer=imputer,
        scaler=scaler,
        smote=smote,
        metadata=metadata,
    )


def plot_smote_distribution(
    metadata: PreprocessingMetadata,
    output_path: Path | None = None,
) -> Path:
    """Render and save the before/after SMOTE class distribution chart as PNG."""
    target = Path(output_path) if output_path is not None else (PATHS.charts / "smote_distribution.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    palette = BRAND.palette
    before = metadata.train_before_smote
    after = metadata.train_after_smote

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), dpi=180)
    fig.patch.set_facecolor(palette.deep_navy)

    panels = [
        (
            axes[0],
            "Training Split — Before SMOTE",
            [before.legitimate, before.fraudulent],
            [before.legitimate_pct, before.fraudulent_pct],
            f"Imbalance Ratio: {before.imbalance_ratio:,.2f} : 1",
        ),
        (
            axes[1],
            "Training Split — After SMOTE (Supervised Only)",
            [after.legitimate, after.fraudulent],
            [after.legitimate_pct, after.fraudulent_pct],
            f"Balanced Ratio: {after.imbalance_ratio:,.2f} : 1",
        ),
    ]

    class_names = ["Legitimate (0)", "Fraudulent (1)"]
    bar_colors = [palette.success_green, palette.alert_red]
    max_val = max(before.legitimate, after.legitimate, after.fraudulent, 1)

    for ax, title, counts, pcts, subtitle in panels:
        ax.set_facecolor(palette.midnight_blue)
        bars = ax.bar(
            class_names,
            counts,
            color=bar_colors,
            edgecolor=palette.cyan,
            linewidth=1.1,
            width=0.52,
        )
        ax.set_ylim(0, max_val * 1.22)
        ax.set_title(title, color=palette.soft_white, fontsize=13, fontweight="bold", pad=18)
        ax.text(
            0.5,
            1.01,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color=palette.cyan,
            fontsize=10,
        )
        ax.set_ylabel("Transaction Count", color=palette.soft_white, fontsize=10.5)
        ax.tick_params(axis="both", colors=palette.soft_white, labelsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.22, color="#94A3B8")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#1E293B")

        for bar, cnt, pct in zip(bars, counts, pcts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_val * 0.025,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                color=palette.soft_white,
                fontsize=10,
                fontweight="bold",
            )

    fig.suptitle(
        f"{BRAND.name} — SMOTE Resampling Impact (Leakage-Free Training Split)",
        color=palette.soft_white,
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Note: SMOTE applied strictly to supervised training data. Test set and Isolation Forest inputs remain unresampled.",
        ha="center",
        color="#94A3B8",
        fontsize=9.5,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(target, dpi=180, facecolor=palette.deep_navy)
    plt.close(fig)
    return target


def save_preprocessing_artifacts(
    preprocessed: PreprocessedData,
    reports_dir: Path | None = None,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
) -> dict[str, Path]:
    """Persist preprocessing metadata JSON/MD, fitted preprocessor, and SMOTE chart."""
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    chg_dir = Path(charts_dir) if charts_dir is not None else PATHS.charts

    rep_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)
    chg_dir.mkdir(parents=True, exist_ok=True)

    meta = preprocessed.metadata
    info_json_path = rep_dir / "preprocessing_info.json"
    info_json_path.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")

    md_path = rep_dir / "preprocessing_report.md"
    orig = meta.original_distribution
    before = meta.train_before_smote
    after = meta.train_after_smote
    test_dist = meta.test_distribution

    report_md = f"""# {BRAND.name} — Preprocessing & Imbalanced Data Report

**System:** {BRAND.subtitle}

---

## 1. Data Cleaning & Leakage Prevention

- **Raw Dimensions:** {meta.raw_rows:,} rows × {meta.raw_columns} columns
- **Missing Values Detected:** {meta.missing_values_total:,} (Target nulls dropped: {meta.missing_target_rows_dropped:,}; feature median imputer fitted on `X_train` only)
- **Duplicate Records Detected:** {meta.duplicate_rows_detected:,} (Breakdown: {meta.duplicate_by_class if meta.duplicate_by_class else "None"})
- **Duplicates Removed Before Split:** `{meta.duplicates_removed}` (Cleaned rows: {meta.cleaned_rows:,})
- **Stratified Split:** {int((1 - meta.test_size) * 100)}% Train / {int(meta.test_size * 100)}% Test (`random_state={meta.random_state}`)
- **Feature Scaling:** `{meta.scaler_type}` fitted exclusively on `X_train` for `{", ".join(meta.scaled_columns)}`

---

## 2. Why Fraudulent Transactions Are Rare

{meta.imbalance_explanation}

---

## 3. Class Distributions & SMOTE Impact

| Split / Stage | Total | Legitimate (0) | Fraudulent (1) | Fraud % | Imbalance Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original (Cleaned) | {orig.total:,} | {orig.legitimate:,} | {orig.fraudulent:,} | {orig.fraudulent_pct:.4f}% | {orig.imbalance_ratio:,.2f} : 1 |
| Train Before SMOTE | {before.total:,} | {before.legitimate:,} | {before.fraudulent:,} | {before.fraudulent_pct:.4f}% | {before.imbalance_ratio:,.2f} : 1 |
| Train After SMOTE (Supervised) | {after.total:,} | {after.legitimate:,} | {after.fraudulent:,} | {after.fraudulent_pct:.4f}% | {after.imbalance_ratio:,.2f} : 1 |
| Untouched Test Split | {test_dist.total:,} | {test_dist.legitimate:,} | {test_dist.fraudulent:,} | {test_dist.fraudulent_pct:.4f}% | {test_dist.imbalance_ratio:,.2f} : 1 |

---

## 4. Supervised vs Unsupervised Separation

- **Supervised Benchmark Input:** `(X_train_smote, y_train_smote)` with shape `{preprocessed.X_train_smote.shape}`
- **Isolation Forest Input:** `X_train_unsupervised` with shape `{preprocessed.X_train_unsupervised.shape}` (no SMOTE applied)
- **Evaluation Input:** `(X_test, y_test)` with shape `{preprocessed.X_test.shape}`
"""
    md_path.write_text(report_md, encoding="utf-8")

    preprocessor_path = mod_dir / "preprocessor.joblib"
    joblib.dump(
        {
            "imputer": preprocessed.imputer,
            "scaler": preprocessed.scaler,
            "feature_columns": list(FEATURE_COLUMNS),
            "scaled_columns": list(SCALED_COLUMNS),
            "metadata": meta.to_dict(),
        },
        preprocessor_path,
    )

    chart_path = plot_smote_distribution(meta, output_path=chg_dir / "smote_distribution.png")

    return {
        "preprocessing_info_json": info_json_path,
        "preprocessing_report_md": md_path,
        "preprocessor_joblib": preprocessor_path,
        "smote_distribution_png": chart_path,
    }
