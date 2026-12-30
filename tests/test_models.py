"""Unit and integration tests for Phase 4 ML model development."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main as cli_main
from src.data_loader import EXPECTED_COLUMNS
from src.models import (
    ISOLATION_FOREST_FILENAME,
    IsolationForestConfig,
    ModelTrainingError,
    RANDOM_FOREST_FILENAME,
    RandomForestConfig,
    compute_empirical_contamination,
    load_model,
    map_isolation_forest_predictions,
    predict_isolation_forest,
    predict_random_forest,
    run_training_pipeline,
    train_isolation_forest,
)
from src.preprocessing import preprocess_credit_card_data


def _make_separable_fraud_fixture(n_legit: int = 180, n_fraud: int = 20) -> pd.DataFrame:
    """Create a small in-memory fixture strictly for unit-testing model pipelines."""
    rng = np.random.default_rng(99)
    legit_v = rng.normal(0.0, 0.8, size=(n_legit, 28))
    fraud_v = rng.normal(3.2, 0.9, size=(n_fraud, 28))
    v_all = np.vstack([legit_v, fraud_v])

    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 170000.0, n_total),
        **{f"V{i + 1}": v_all[:, i] for i in range(28)},
        "Amount": np.concatenate(
            [
                np.round(rng.uniform(5.0, 120.0, size=n_legit), 2),
                np.round(rng.uniform(250.0, 900.0, size=n_fraud), 2),
            ]
        ),
        "Class": np.array([0] * n_legit + [1] * n_fraud, dtype=int),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def test_isolation_forest_label_mapping() -> None:
    """Isolation Forest outputs (1 inlier, -1 outlier) must map to (0 Legitimate, 1 Fraudulent)."""
    raw = np.array([1, -1, 1, 1, -1])
    mapped = map_isolation_forest_predictions(raw)
    assert mapped.tolist() == [0, 1, 0, 0, 1]

    with pytest.raises(ModelTrainingError):
        map_isolation_forest_predictions(np.array([1, 0, -1]))


def test_contamination_computation_and_validation() -> None:
    """Empirical contamination clips into (0, 0.5] and invalid explicit configs fail."""
    y_train = pd.Series([0] * 99 + [1])
    assert compute_empirical_contamination(y_train) == pytest.approx(0.01)

    df = _make_separable_fraud_fixture()
    prep = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    with pytest.raises(ModelTrainingError):
        train_isolation_forest(
            prep.X_train_unsupervised,
            config=IsolationForestConfig(contamination=0.0),
        )

    with pytest.raises(ModelTrainingError):
        train_isolation_forest(
            prep.X_train_unsupervised,
            config=IsolationForestConfig(contamination=0.75),
        )


def test_training_pipeline_separation_comparison_and_joblib_persistence(tmp_path: Path) -> None:
    """Verify both models train on their respective splits, evaluate identically, and save via Joblib."""
    df = _make_separable_fraud_fixture(n_legit=180, n_fraud=20)
    prep = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    result = run_training_pipeline(
        preprocessed=prep,
        if_config=IsolationForestConfig(n_estimators=50, random_state=42),
        rf_config=RandomForestConfig(n_estimators=50, random_state=42),
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    # Confirm Isolation Forest trained on unresampled train (160) & RF trained on SMOTE train (288)
    assert result.if_evaluation.train_samples == 160
    assert result.rf_evaluation.train_samples == 288
    # Confirm identical test sample count
    assert result.if_evaluation.test_samples == 40
    assert result.rf_evaluation.test_samples == 40

    # Confirm expected Joblib files exist and load back with identical predictions
    if_pkl = models_dir / ISOLATION_FOREST_FILENAME
    rf_pkl = models_dir / RANDOM_FOREST_FILENAME
    assert if_pkl.is_file() and if_pkl.stat().st_size > 0
    assert rf_pkl.is_file() and rf_pkl.stat().st_size > 0

    reloaded_if = load_model(if_pkl)
    reloaded_rf = load_model(rf_pkl)

    reloaded_if_preds, _, _ = predict_isolation_forest(reloaded_if, prep.X_test)
    reloaded_rf_preds, _, _ = predict_random_forest(reloaded_rf, prep.X_test)
    assert np.array_equal(reloaded_if_preds, result.if_predictions)
    assert np.array_equal(reloaded_rf_preds, result.rf_predictions)

    # Confirm comparison JSON contains real metrics
    comp_payload = json.loads((reports_dir / "model_comparison.json").read_text(encoding="utf-8"))
    assert comp_payload["identical_test_samples"] == 40
    assert "isolation_forest" in comp_payload["models"]
    assert "random_forest_smote" in comp_payload["models"]


def test_cli_train_handles_missing_dataset_gracefully(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --train must exit cleanly with instructions when dataset/creditcard.csv is missing."""
    missing = tmp_path / "creditcard.csv"
    exit_code = cli_main(["--train", "--dataset", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Dataset not found" in captured.out
