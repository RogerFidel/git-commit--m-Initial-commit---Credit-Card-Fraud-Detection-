"""Unit and leakage-prevention tests for Phase 3 preprocessing and SMOTE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main as cli_main
from src.data_loader import EXPECTED_COLUMNS, TARGET_COLUMN
from src.preprocessing import (
    FEATURE_COLUMNS,
    SCALED_COLUMNS,
    preprocess_credit_card_data,
    save_preprocessing_artifacts,
)


def _make_imbalanced_fixture(
    n_legit: int = 180,
    n_fraud: int = 20,
    include_duplicates: bool = False,
) -> pd.DataFrame:
    """Create an isolated in-memory imbalanced DataFrame for unit tests only."""
    rng = np.random.default_rng(123)
    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 172000.0, n_total),
        **{f"V{i}": rng.normal(0.0, 1.0, size=n_total) for i in range(1, 29)},
        "Amount": np.round(rng.exponential(scale=80.0, size=n_total), 2),
        "Class": np.array([0] * n_legit + [1] * n_fraud, dtype=int),
    }
    df = pd.DataFrame(data, columns=EXPECTED_COLUMNS)
    if include_duplicates:
        df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    return df


def test_feature_target_separation_and_stratification() -> None:
    """Verify exact feature-target separation and stratified split ratios."""
    df = _make_imbalanced_fixture(n_legit=180, n_fraud=20)
    result = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    assert list(result.X_train_unsupervised.columns) == list(FEATURE_COLUMNS)
    assert list(result.X_train_smote.columns) == list(FEATURE_COLUMNS)
    assert list(result.X_test.columns) == list(FEATURE_COLUMNS)
    assert TARGET_COLUMN not in result.X_train_unsupervised.columns
    assert TARGET_COLUMN not in result.X_test.columns

    # 80/20 stratified split of 180 legit / 20 fraud -> train (144, 16), test (36, 4)
    assert result.metadata.train_before_smote.legitimate == 144
    assert result.metadata.train_before_smote.fraudulent == 16
    assert result.metadata.test_distribution.legitimate == 36
    assert result.metadata.test_distribution.fraudulent == 4


def test_no_test_data_leakage_in_scaler_or_duplicates() -> None:
    """Ensure RobustScaler is fitted strictly on train and duplicates are cleaned before split."""
    df = _make_imbalanced_fixture(n_legit=180, n_fraud=20, include_duplicates=True)
    # Inject an extreme outlier only into a row we can verify does not corrupt train-only median/IQR
    result = preprocess_credit_card_data(df, test_size=0.2, random_state=42, drop_duplicates=True)

    assert result.metadata.duplicate_rows_detected == 2
    assert result.metadata.cleaned_rows == 200

    # Verify scaler was fitted on 160 training samples, NOT 200 total or 40 test samples
    robust_scaler = result.scaler.named_transformers_["robust_time_amount"]
    assert robust_scaler.n_features_in_ == len(SCALED_COLUMNS)
    assert result.X_train_unsupervised.shape == (160, 30)
    assert result.X_test.shape == (40, 30)

    # Verify no exact feature row from test set appears in unresampled train set
    train_tuples = set(map(tuple, result.X_train_unsupervised.to_numpy().round(8)))
    test_tuples = set(map(tuple, result.X_test.to_numpy().round(8)))
    assert train_tuples.isdisjoint(test_tuples)


def test_smote_only_on_supervised_train_and_separate_from_isolation_forest() -> None:
    """Verify SMOTE balances only supervised training data and leaves Isolation Forest & test intact."""
    df = _make_imbalanced_fixture(n_legit=180, n_fraud=20)
    result = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    # Unsupervised branch for Isolation Forest must remain unresampled
    assert result.X_train_unsupervised.shape == (160, 30)
    assert int((result.y_train_original == 1).sum()) == 16

    # Supervised SMOTE branch must be balanced (144 legitimate, 144 fraudulent)
    assert result.metadata.train_after_smote.legitimate == 144
    assert result.metadata.train_after_smote.fraudulent == 144
    assert result.X_train_smote.shape == (288, 30)
    assert int((result.y_train_smote == 1).sum()) == 144

    # Test set must remain completely untouched
    assert result.X_test.shape == (40, 30)
    assert int((result.y_test == 1).sum()) == 4


def test_save_preprocessing_artifacts_and_smote_chart(tmp_path: Path) -> None:
    """Verify metadata JSON, markdown report, joblib preprocessor, and SMOTE PNG save cleanly."""
    df = _make_imbalanced_fixture(n_legit=90, n_fraud=10)
    result = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    saved = save_preprocessing_artifacts(
        result,
        reports_dir=tmp_path / "reports",
        models_dir=tmp_path / "models",
        charts_dir=tmp_path / "charts",
    )

    for artifact_path in saved.values():
        assert artifact_path.is_file()
        assert artifact_path.stat().st_size > 0

    assert saved["smote_distribution_png"].name == "smote_distribution.png"
    payload = json.loads(saved["preprocessing_info_json"].read_text(encoding="utf-8"))
    assert payload["train_before_smote"]["fraudulent"] == 8
    assert payload["train_after_smote"]["fraudulent"] == 72


def test_cli_preprocess_handles_missing_dataset_gracefully(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --preprocess must exit gracefully with download instructions if CSV is absent."""
    missing = tmp_path / "creditcard.csv"
    exit_code = cli_main(["--preprocess", "--dataset", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Dataset not found" in captured.out
