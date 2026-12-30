"""Real-time and batch fraud inference service for FRAUDGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import PATHS
from src.data_loader import SchemaValidationError
from src.models import (
    DECISION_TREE_FILENAME,
    ISOLATION_FOREST_FILENAME,
    LIGHTGBM_FILENAME,
    LOGISTIC_REGRESSION_FILENAME,
    ModelTrainingError,
    RANDOM_FOREST_FILENAME,
    XGBOOST_FILENAME,
    load_model,
    predict_isolation_forest,
    predict_supervised_model,
)
from src.preprocessing import FEATURE_COLUMNS, SCALED_COLUMNS

PREPROCESSOR_FILENAME = "preprocessor.joblib"

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "isolation_forest": {
        "label": "Isolation Forest (Unsupervised Anomaly Detection)",
        "filename": ISOLATION_FOREST_FILENAME,
    },
    "random_forest_smote": {
        "label": "SMOTE + Random Forest (Supervised Benchmark)",
        "filename": RANDOM_FOREST_FILENAME,
    },
    "logistic_regression_smote": {
        "label": "SMOTE + Logistic Regression (Linear Classifier)",
        "filename": LOGISTIC_REGRESSION_FILENAME,
    },
    "decision_tree_smote": {
        "label": "SMOTE + Decision Tree (Tree Classifier)",
        "filename": DECISION_TREE_FILENAME,
    },
    "xgboost_smote": {
        "label": "SMOTE + XGBoost (Gradient Boosting)",
        "filename": XGBOOST_FILENAME,
    },
    "lightgbm_smote": {
        "label": "SMOTE + LightGBM (Gradient Boosting)",
        "filename": LIGHTGBM_FILENAME,
    },
}


@dataclass(frozen=True)
class ModelArtifactStatus:
    """Availability status of a serialized model or preprocessor file."""

    key: str
    label: str
    path: Path
    exists: bool
    size_kb: float | None
    updated_at: str | None


@dataclass(frozen=True)
class BatchPredictionResult:
    """Output summary and annotated records from a batch fraud detection run."""

    model_key: str
    model_label: str
    total_transactions: int
    legitimate_count: int
    fraud_count: int
    fraud_pct: float
    flagged_amount: float
    inference_seconds: float
    results_df: pd.DataFrame


def _inspect_file(key: str, label: str, path: Path) -> ModelArtifactStatus:
    """Inspect existence, file size, and last modified timestamp of an artifact."""
    if not path.is_file():
        return ModelArtifactStatus(
            key=key,
            label=label,
            path=path,
            exists=False,
            size_kb=None,
            updated_at=None,
        )
    stat = path.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return ModelArtifactStatus(
        key=key,
        label=label,
        path=path,
        exists=True,
        size_kb=round(stat.st_size / 1024.0, 2),
        updated_at=modified,
    )


def discover_model_inventory(models_dir: Path | None = None) -> dict[str, ModelArtifactStatus]:
    """Check availability of preprocessor and trained model artifacts."""
    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    inventory = {
        "preprocessor": _inspect_file(
            "preprocessor",
            "Feature Preprocessor (RobustScaler + Imputer)",
            mod_dir / PREPROCESSOR_FILENAME,
        )
    }
    for key, info in MODEL_CATALOG.items():
        inventory[key] = _inspect_file(key, info["label"], mod_dir / info["filename"])
    return inventory


def validate_inference_dataframe(df: pd.DataFrame) -> None:
    """Validate uploaded transaction CSV columns and numeric integrity prior to inference."""
    if df.empty:
        raise SchemaValidationError("Uploaded CSV contains 0 transaction records.")

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"Uploaded CSV is missing required feature columns: {', '.join(missing)}"
        )

    non_numeric = [
        col
        for col in FEATURE_COLUMNS
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise SchemaValidationError(
            f"Expected numeric values in feature columns: {', '.join(non_numeric)}"
        )

    inf_cols = [col for col in FEATURE_COLUMNS if np.isinf(df[col].to_numpy(dtype=float)).any()]
    if inf_cols:
        raise SchemaValidationError(
            f"Unexpected infinity (+/-inf) values in feature columns: {', '.join(inf_cols)}"
        )


def preprocess_for_inference(
    df: pd.DataFrame,
    preprocessor_path: Path | None = None,
) -> pd.DataFrame:
    """Apply the persisted training imputer and RobustScaler to new transactions."""
    validate_inference_dataframe(df)
    resolved_path = Path(preprocessor_path) if preprocessor_path is not None else (PATHS.models / PREPROCESSOR_FILENAME)
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Preprocessor artifact not found at {resolved_path}. "
            "Run `python main.py --train` first to generate trained artifacts."
        )

    try:
        bundle = joblib.load(resolved_path)
        imputer = bundle["imputer"]
        scaler = bundle["scaler"]
    except Exception as exc:
        raise ModelTrainingError(
            f"Failed to load valid preprocessor bundle from {resolved_path}: {exc}"
        ) from exc

    X_raw = df.loc[:, list(FEATURE_COLUMNS)].copy()
    X_imputed = pd.DataFrame(
        imputer.transform(X_raw),
        columns=list(FEATURE_COLUMNS),
        index=X_raw.index,
    )
    ordered_cols = [*SCALED_COLUMNS, *[c for c in FEATURE_COLUMNS if c not in SCALED_COLUMNS]]
    X_scaled_arr = scaler.transform(X_imputed)
    return pd.DataFrame(
        X_scaled_arr,
        columns=ordered_cols,
        index=X_imputed.index,
    ).loc[:, list(FEATURE_COLUMNS)]


def _assign_risk_tier(score: float, prediction: int, is_probability: bool) -> str:
    """Map continuous score and binary flag into human-readable risk tiers."""
    if prediction == 1:
        if is_probability and score >= 0.85:
            return "Critical"
        return "High Risk"
    if is_probability and score >= 0.25:
        return "Elevated"
    return "Low"


def run_batch_fraud_detection(
    df: pd.DataFrame,
    model_key: str,
    models_dir: Path | None = None,
) -> BatchPredictionResult:
    """Run real batch fraud detection using persisted models and preprocessor."""
    if model_key not in MODEL_CATALOG:
        raise ValueError(f"Unsupported model key '{model_key}'. Choose from: {list(MODEL_CATALOG)}.")

    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    X_scaled = preprocess_for_inference(df, preprocessor_path=mod_dir / PREPROCESSOR_FILENAME)

    model_info = MODEL_CATALOG[model_key]
    model = load_model(mod_dir / model_info["filename"])

    if model_key == "isolation_forest":
        preds, scores, infer_time = predict_isolation_forest(model, X_scaled)
        score_label = "Anomaly Score"
        is_prob = False
    else:
        preds, scores, infer_time = predict_supervised_model(model, X_scaled)
        score_label = "Fraud Probability"
        is_prob = True

    annotated = df.copy()
    annotated["Prediction"] = preds
    annotated["Prediction_Label"] = np.where(preds == 1, "Fraudulent", "Legitimate")
    annotated[score_label] = np.round(scores.astype(float), 4)
    annotated["Risk_Tier"] = [
        _assign_risk_tier(float(s), int(p), is_prob) for s, p in zip(scores, preds)
    ]

    total = int(len(preds))
    fraud_cnt = int((preds == 1).sum())
    legit_cnt = total - fraud_cnt
    fraud_pct = round((fraud_cnt / total) * 100.0, 4) if total else 0.0
    flagged_amount = round(float(annotated.loc[preds == 1, "Amount"].fillna(0.0).sum()), 2)

    return BatchPredictionResult(
        model_key=model_key,
        model_label=model_info["label"],
        total_transactions=total,
        legitimate_count=legit_cnt,
        fraud_count=fraud_cnt,
        fraud_pct=fraud_pct,
        flagged_amount=flagged_amount,
        inference_seconds=infer_time,
        results_df=annotated,
    )


def load_saved_model_comparison(reports_dir: Path | None = None) -> dict[str, Any] | None:
    """Load persisted Phase 4/5 comparison metrics if available, else return None."""
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    json_path = rep_dir / "model_comparison.json"
    if not json_path.is_file():
        return None
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
