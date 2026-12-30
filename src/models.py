"""Machine Learning model development, multi-model training, and persistence for FRAUDGUARD AI.

Models supported:
- Primary Unsupervised Anomaly Detector: Isolation Forest (unresampled training features)
- Supervised SMOTE Benchmarks (trained on SMOTE-balanced training split only):
  * Random Forest (``random_forest_smote.pkl``)
  * Logistic Regression (``logistic_regression_smote.pkl``)
  * Decision Tree (``decision_tree_smote.pkl``)
  * XGBoost (``xgboost_smote.pkl``)
  * LightGBM (``lightgbm_smote.pkl``)

All models are evaluated on identical, untouched test samples (X_test, y_test)
and serialized with Joblib inside ``models/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import BRAND, PATHS
from src.preprocessing import PreprocessedData

ISOLATION_FOREST_FILENAME = "isolation_forest.pkl"
RANDOM_FOREST_FILENAME = "random_forest_smote.pkl"
LOGISTIC_REGRESSION_FILENAME = "logistic_regression_smote.pkl"
DECISION_TREE_FILENAME = "decision_tree_smote.pkl"
XGBOOST_FILENAME = "xgboost_smote.pkl"
LIGHTGBM_FILENAME = "lightgbm_smote.pkl"


class ModelTrainingError(RuntimeError):
    """Raised when model initialization, training, or persistence fails."""


@dataclass(frozen=True)
class IsolationForestConfig:
    """Configuration for the primary Isolation Forest anomaly detector."""

    n_estimators: int = 150
    max_samples: str | int | float = "auto"
    contamination: float | None = None
    max_features: float = 1.0
    random_state: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class RandomForestConfig:
    """Configuration for the supervised SMOTE + Random Forest benchmark."""

    n_estimators: int = 100
    max_depth: int | None = 20
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    random_state: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class SupervisedModelSpec:
    """Registry entry describing a SMOTE-trained supervised classifier."""

    key: str
    display_name: str
    paradigm: str
    filename: str
    builder: Callable[[int], Any]


def _build_supervised_specs(rf_config: RandomForestConfig | None = None) -> dict[str, SupervisedModelSpec]:
    """Return the canonical registry of supported supervised SMOTE classifiers."""
    rf_cfg = rf_config or RandomForestConfig()
    return {
        "random_forest_smote": SupervisedModelSpec(
            key="random_forest_smote",
            display_name="SMOTE + Random Forest",
            paradigm="Supervised Benchmark (SMOTE Train)",
            filename=RANDOM_FOREST_FILENAME,
            builder=lambda seed: RandomForestClassifier(
                n_estimators=rf_cfg.n_estimators,
                max_depth=rf_cfg.max_depth,
                min_samples_split=rf_cfg.min_samples_split,
                min_samples_leaf=rf_cfg.min_samples_leaf,
                random_state=rf_cfg.random_state if rf_config is not None else seed,
                n_jobs=rf_cfg.n_jobs,
            ),
        ),
        "logistic_regression_smote": SupervisedModelSpec(
            key="logistic_regression_smote",
            display_name="SMOTE + Logistic Regression",
            paradigm="Supervised Linear Benchmark (SMOTE Train)",
            filename=LOGISTIC_REGRESSION_FILENAME,
            builder=lambda seed: LogisticRegression(
                max_iter=1000,
                random_state=seed,
            ),
        ),
        "decision_tree_smote": SupervisedModelSpec(
            key="decision_tree_smote",
            display_name="SMOTE + Decision Tree",
            paradigm="Supervised Tree Benchmark (SMOTE Train)",
            filename=DECISION_TREE_FILENAME,
            builder=lambda seed: DecisionTreeClassifier(
                max_depth=16,
                random_state=seed,
            ),
        ),
        "xgboost_smote": SupervisedModelSpec(
            key="xgboost_smote",
            display_name="SMOTE + XGBoost",
            paradigm="Supervised Gradient Boosting (SMOTE Train)",
            filename=XGBOOST_FILENAME,
            builder=lambda seed: XGBClassifier(
                n_estimators=120,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        "lightgbm_smote": SupervisedModelSpec(
            key="lightgbm_smote",
            display_name="SMOTE + LightGBM",
            paradigm="Supervised LightGBM (SMOTE Train)",
            filename=LIGHTGBM_FILENAME,
            builder=lambda seed: LGBMClassifier(
                n_estimators=120,
                learning_rate=0.1,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    }


MODEL_FILENAMES: dict[str, str] = {
    "isolation_forest": ISOLATION_FOREST_FILENAME,
    **{spec.key: spec.filename for spec in _build_supervised_specs().values()},
}


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Metrics and timing observed for a single model on the test set."""

    model_name: str
    model_type: str
    train_samples: int
    test_samples: int
    train_seconds: float
    inference_seconds: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None
    pr_auc: float | None
    confusion_matrix: dict[str, int]
    predicted_fraud_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a plain dictionary."""
        return asdict(self)


@dataclass
class TrainingPipelineResult:
    """Full Phase 4 output containing trained models, predictions, and comparison."""

    isolation_forest: IsolationForest
    random_forest: RandomForestClassifier
    if_contamination: float
    if_evaluation: ModelEvaluationResult
    rf_evaluation: ModelEvaluationResult
    if_predictions: np.ndarray
    if_risk_scores: np.ndarray
    rf_predictions: np.ndarray
    rf_probabilities: np.ndarray
    saved_paths: dict[str, Path]
    trained_models: dict[str, Any] = field(default_factory=dict)
    evaluations: dict[str, ModelEvaluationResult] = field(default_factory=dict)
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    risk_scores: dict[str, np.ndarray] = field(default_factory=dict)


def compute_empirical_contamination(y_train: pd.Series) -> float:
    """Compute a valid Isolation Forest contamination rate from training labels."""
    if y_train.empty:
        raise ModelTrainingError("Cannot compute contamination from an empty target series.")
    fraud_rate = float((y_train == 1).mean())
    return float(np.clip(fraud_rate, 1e-4, 0.5))


def _resolve_contamination(
    configured: float | None,
    y_train_reference: pd.Series | None,
) -> float:
    """Validate explicit contamination or derive it from training prevalence."""
    if configured is None:
        if y_train_reference is None:
            return 0.002
        return compute_empirical_contamination(y_train_reference)

    if not 0.0 < configured <= 0.5:
        raise ModelTrainingError(
            f"Isolation Forest contamination must be in (0.0, 0.5], got {configured}."
        )
    return float(configured)


def map_isolation_forest_predictions(raw_predictions: np.ndarray) -> np.ndarray:
    """Map Isolation Forest outputs (+1 inlier, -1 outlier) to (0 Legitimate, 1 Fraudulent)."""
    arr = np.asarray(raw_predictions)
    unexpected = set(np.unique(arr).tolist()) - {-1, 1}
    if unexpected:
        raise ModelTrainingError(
            f"Unexpected Isolation Forest raw labels {sorted(unexpected)}; expected only -1 and 1."
        )
    return np.where(arr == -1, 1, 0).astype(int)


def train_isolation_forest(
    X_train_unsupervised: pd.DataFrame,
    y_train_reference: pd.Series | None = None,
    config: IsolationForestConfig | None = None,
) -> tuple[IsolationForest, float, float]:
    """Train Isolation Forest strictly on the original unresampled training features."""
    if X_train_unsupervised.empty:
        raise ModelTrainingError("Cannot train Isolation Forest on an empty feature matrix.")

    cfg = config or IsolationForestConfig()
    contamination = _resolve_contamination(cfg.contamination, y_train_reference)

    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        max_samples=cfg.max_samples,
        contamination=contamination,
        max_features=cfg.max_features,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )

    start = time.perf_counter()
    model.fit(X_train_unsupervised)
    elapsed = round(time.perf_counter() - start, 4)
    return model, contamination, elapsed


def predict_isolation_forest(
    model: IsolationForest,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate binary fraud labels (0/1) and anomaly risk scores from Isolation Forest."""
    if X.empty:
        raise ModelTrainingError("Cannot run Isolation Forest inference on an empty DataFrame.")

    start = time.perf_counter()
    raw_preds = model.predict(X)
    binary_preds = map_isolation_forest_predictions(raw_preds)
    risk_scores = -model.decision_function(X)
    elapsed = round(time.perf_counter() - start, 4)
    return binary_preds, risk_scores, elapsed


def train_supervised_model(
    estimator: Any,
    X_train_smote: pd.DataFrame,
    y_train_smote: pd.Series,
) -> tuple[Any, float]:
    """Fit any supervised sklearn-compatible classifier on SMOTE training data."""
    if X_train_smote.empty or y_train_smote.empty:
        raise ModelTrainingError("Cannot train supervised model on empty SMOTE training data.")
    if len(X_train_smote) != len(y_train_smote):
        raise ModelTrainingError(
            f"Feature/target length mismatch: {len(X_train_smote)} vs {len(y_train_smote)}."
        )

    start = time.perf_counter()
    estimator.fit(X_train_smote, y_train_smote)
    elapsed = round(time.perf_counter() - start, 4)
    return estimator, elapsed


def predict_supervised_model(
    model: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Predict binary fraud labels (0/1) and fraud probabilities for a supervised model."""
    if X.empty:
        raise ModelTrainingError("Cannot run supervised inference on an empty DataFrame.")

    start = time.perf_counter()
    preds = np.asarray(model.predict(X), dtype=int)
    if hasattr(model, "predict_proba"):
        proba_matrix = model.predict_proba(X)
        class_list = list(getattr(model, "classes_", [0, 1]))
        if 1 in class_list:
            fraud_probs = proba_matrix[:, class_list.index(1)].astype(float)
        else:
            fraud_probs = np.zeros(len(X), dtype=float)
    elif hasattr(model, "decision_function"):
        fraud_probs = np.asarray(model.decision_function(X), dtype=float)
    else:
        fraud_probs = preds.astype(float)
    elapsed = round(time.perf_counter() - start, 4)
    return preds, fraud_probs, elapsed


def train_random_forest_smote(
    X_train_smote: pd.DataFrame,
    y_train_smote: pd.Series,
    config: RandomForestConfig | None = None,
) -> tuple[RandomForestClassifier, float]:
    """Train the supervised Random Forest benchmark on SMOTE-resampled training data."""
    cfg = config or RandomForestConfig()
    estimator = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_split=cfg.min_samples_split,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    return train_supervised_model(estimator, X_train_smote, y_train_smote)


predict_random_forest = predict_supervised_model


def evaluate_predictions(
    model_name: str,
    model_type: str,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    risk_scores: np.ndarray | None,
    train_samples: int,
    train_seconds: float,
    inference_seconds: float,
) -> ModelEvaluationResult:
    """Evaluate predictions on identical test samples without inventing metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()

    unique_classes = np.unique(y_true_arr)
    roc_auc: float | None = None
    pr_auc: float | None = None
    if risk_scores is not None and len(unique_classes) > 1:
        roc_auc = round(float(roc_auc_score(y_true_arr, risk_scores)), 4)
        pr_auc = round(float(average_precision_score(y_true_arr, risk_scores)), 4)

    return ModelEvaluationResult(
        model_name=model_name,
        model_type=model_type,
        train_samples=int(train_samples),
        test_samples=int(len(y_true_arr)),
        train_seconds=train_seconds,
        inference_seconds=inference_seconds,
        accuracy=round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        precision=round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        recall=round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        f1_score=round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        predicted_fraud_count=int((y_pred_arr == 1).sum()),
    )


def save_model(model: Any, output_path: Path) -> Path:
    """Persist a trained model to disk with Joblib."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(model, target)
    except OSError as exc:
        raise ModelTrainingError(f"Failed to save model to {target}: {exc}") from exc
    return target


def load_model(model_path: Path) -> Any:
    """Load a serialized Joblib model from disk."""
    resolved = Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    try:
        return joblib.load(resolved)
    except Exception as exc:
        raise ModelTrainingError(f"Failed to load model from {resolved}: {exc}") from exc


def save_comparison_reports(
    evaluations: dict[str, ModelEvaluationResult],
    if_contamination: float,
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Write real multi-model side-by-side comparison artifacts (JSON and Markdown)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "model_comparison.json"
    md_path = reports_dir / "model_comparison.md"

    first_eval = next(iter(evaluations.values()))
    payload = {
        "brand": BRAND.name,
        "identical_test_samples": first_eval.test_samples,
        "isolation_forest_contamination": round(if_contamination, 6),
        "models": {key: ev.to_dict() for key, ev in evaluations.items()},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _fmt_opt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    rows = [
        f"| {ev.model_name} | {ev.model_type} | {ev.train_samples:,} | {ev.accuracy:.4f} | "
        f"{ev.precision:.4f} | {ev.recall:.4f} | {ev.f1_score:.4f} | {_fmt_opt(ev.roc_auc)} | "
        f"{_fmt_opt(ev.pr_auc)} | {ev.train_seconds:.4f} |"
        for ev in evaluations.values()
    ]
    md_content = (
        f"# {BRAND.name} — Model Training & Comparison Summary\n\n"
        f"**Identical Untouched Test Samples Evaluated:** {first_eval.test_samples:,}\n"
        f"**Isolation Forest Contamination:** `{if_contamination:.6f}`\n\n"
        "| Model | Paradigm | Train Rows | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train (s) |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(rows)
        + "\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    return json_path, md_path


def run_training_pipeline(
    preprocessed: PreprocessedData,
    if_config: IsolationForestConfig | None = None,
    rf_config: RandomForestConfig | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    random_state: int = 42,
    skip_existing: bool = False,
) -> TrainingPipelineResult:
    """Train (or load if skip_existing=True), evaluate on identical test samples, and persist all models."""
    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    mod_dir.mkdir(parents=True, exist_ok=True)

    trained_models: dict[str, Any] = {}
    evaluations: dict[str, ModelEvaluationResult] = {}
    predictions: dict[str, np.ndarray] = {}
    risk_scores: dict[str, np.ndarray] = {}
    saved_paths: dict[str, Path] = {}

    # 1. Primary Model: Isolation Forest (original unresampled training features)
    if_path = mod_dir / ISOLATION_FOREST_FILENAME
    if skip_existing and if_path.is_file():
        if_model = load_model(if_path)
        resolved_contamination = float(getattr(if_model, "contamination", 0.002))
        if_train_time = 0.0
    else:
        if_model, resolved_contamination, if_train_time = train_isolation_forest(
            X_train_unsupervised=preprocessed.X_train_unsupervised,
            y_train_reference=preprocessed.y_train_original,
            config=if_config,
        )
        save_model(if_model, if_path)

    if_preds, if_scores, if_infer_time = predict_isolation_forest(if_model, preprocessed.X_test)
    if_eval = evaluate_predictions(
        model_name="Isolation Forest",
        model_type="Unsupervised Anomaly Detection (Unresampled Train)",
        y_true=preprocessed.y_test,
        y_pred=if_preds,
        risk_scores=if_scores,
        train_samples=len(preprocessed.X_train_unsupervised),
        train_seconds=if_train_time,
        inference_seconds=if_infer_time,
    )
    trained_models["isolation_forest"] = if_model
    evaluations["isolation_forest"] = if_eval
    predictions["isolation_forest"] = if_preds
    risk_scores["isolation_forest"] = if_scores
    saved_paths["isolation_forest_pkl"] = if_path

    # 2. Supervised SMOTE Benchmark Suite
    supervised_specs = _build_supervised_specs(rf_config=rf_config)
    for key, spec in supervised_specs.items():
        model_path = mod_dir / spec.filename
        if skip_existing and model_path.is_file():
            model = load_model(model_path)
            train_time = 0.0
        else:
            estimator = spec.builder(random_state)
            model, train_time = train_supervised_model(
                estimator=estimator,
                X_train_smote=preprocessed.X_train_smote,
                y_train_smote=preprocessed.y_train_smote,
            )
            save_model(model, model_path)

        preds, probs, infer_time = predict_supervised_model(model, preprocessed.X_test)
        ev = evaluate_predictions(
            model_name=spec.display_name,
            model_type=spec.paradigm,
            y_true=preprocessed.y_test,
            y_pred=preds,
            risk_scores=probs,
            train_samples=len(preprocessed.X_train_smote),
            train_seconds=train_time,
            inference_seconds=infer_time,
        )
        trained_models[key] = model
        evaluations[key] = ev
        predictions[key] = preds
        risk_scores[key] = probs
        saved_paths[f"{key}_pkl"] = model_path

    comp_json_path, comp_md_path = save_comparison_reports(
        evaluations=evaluations,
        if_contamination=resolved_contamination,
        reports_dir=rep_dir,
    )
    saved_paths["model_comparison_json"] = comp_json_path
    saved_paths["model_comparison_md"] = comp_md_path

    return TrainingPipelineResult(
        isolation_forest=if_model,
        random_forest=trained_models["random_forest_smote"],
        if_contamination=resolved_contamination,
        if_evaluation=if_eval,
        rf_evaluation=evaluations["random_forest_smote"],
        if_predictions=if_preds,
        if_risk_scores=if_scores,
        rf_predictions=predictions["random_forest_smote"],
        rf_probabilities=risk_scores["random_forest_smote"],
        saved_paths=saved_paths,
        trained_models=trained_models,
        evaluations=evaluations,
        predictions=predictions,
        risk_scores=risk_scores,
    )
