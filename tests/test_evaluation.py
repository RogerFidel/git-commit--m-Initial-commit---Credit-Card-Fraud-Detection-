"""Unit and integration tests for Phase 5 model evaluation and analytics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main as cli_main
from src.data_loader import EXPECTED_COLUMNS
from src.evaluation import (
    evaluate_from_saved_models,
    evaluate_from_training_result,
)
from src.models import (
    IsolationForestConfig,
    RandomForestConfig,
    run_training_pipeline,
)
from src.preprocessing import preprocess_credit_card_data


def _make_evaluation_fixture(n_legit: int = 180, n_fraud: int = 20) -> pd.DataFrame:
    """Create a small in-memory dataset strictly for isolated evaluation unit tests."""
    rng = np.random.default_rng(77)
    legit_v = rng.normal(0.0, 0.85, size=(n_legit, 28))
    fraud_v = rng.normal(3.0, 1.0, size=(n_fraud, 28))
    v_all = np.vstack([legit_v, fraud_v])

    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 170000.0, n_total),
        **{f"V{i + 1}": v_all[:, i] for i in range(28)},
        "Amount": np.concatenate(
            [
                np.round(rng.uniform(5.0, 120.0, size=n_legit), 2),
                np.round(rng.uniform(220.0, 850.0, size=n_fraud), 2),
            ]
        ),
        "Class": np.array([0] * n_legit + [1] * n_fraud, dtype=int),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def test_phase5_evaluation_generates_all_charts_and_report(tmp_path: Path) -> None:
    """Verify all 6 Plotly evaluation charts and model_evaluation.txt generate from real predictions."""
    df = _make_evaluation_fixture(n_legit=180, n_fraud=20)
    prep = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    models_dir = tmp_path / "models"
    charts_dir = tmp_path / "charts"
    reports_dir = tmp_path / "reports"

    train_res = run_training_pipeline(
        preprocessed=prep,
        if_config=IsolationForestConfig(n_estimators=50, random_state=42),
        rf_config=RandomForestConfig(n_estimators=50, random_state=42),
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    bundle = evaluate_from_training_result(
        preprocessed=prep,
        training_result=train_res,
        charts_dir=charts_dir,
        reports_dir=reports_dir,
    )

    expected_charts = {
        "confusion_matrix_isolation_forest",
        "confusion_matrix_random_forest",
        "roc_curve_comparison",
        "precision_recall_curve_comparison",
        "model_performance_comparison",
        "precision_vs_recall_comparison",
    }
    assert set(bundle.chart_paths.keys()) == expected_charts
    for chart_path in bundle.chart_paths.values():
        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0

    assert bundle.report_path.is_file()
    assert bundle.report_path.name == "model_evaluation.txt"
    report_text = bundle.report_path.read_text(encoding="utf-8")

    # Verify required analytical explanations and computed sections exist
    assert "Why Accuracy Alone Is Misleading" in report_text
    assert "Why Fraud Detection Requires Strong Recall" in report_text
    assert "Why Precision Matters" in report_text
    assert "False Positives & False Negatives Trade-Off" in report_text
    assert "Model Limitations & Diagnostic Observations" in report_text
    assert f"{bundle.if_evaluation.accuracy:.4f}" in report_text
    assert f"{bundle.rf_evaluation.pr_auc:.4f}" in report_text


def test_evaluate_from_saved_models_matches_training_metrics(tmp_path: Path) -> None:
    """Verify loading persisted Joblib models yields identical evaluation metrics."""
    df = _make_evaluation_fixture(n_legit=180, n_fraud=20)
    prep = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    models_dir = tmp_path / "models"
    charts_dir = tmp_path / "charts"
    reports_dir = tmp_path / "reports"

    train_res = run_training_pipeline(
        preprocessed=prep,
        if_config=IsolationForestConfig(n_estimators=50, random_state=42),
        rf_config=RandomForestConfig(n_estimators=50, random_state=42),
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    bundle = evaluate_from_saved_models(
        preprocessed=prep,
        models_dir=models_dir,
        charts_dir=charts_dir,
        reports_dir=reports_dir,
    )

    assert bundle.if_evaluation.confusion_matrix == train_res.if_evaluation.confusion_matrix
    assert bundle.rf_evaluation.confusion_matrix == train_res.rf_evaluation.confusion_matrix
    assert bundle.if_evaluation.roc_auc == train_res.if_evaluation.roc_auc
    assert bundle.rf_evaluation.pr_auc == train_res.rf_evaluation.pr_auc


def test_cli_evaluate_handles_missing_dataset_gracefully(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --evaluate must exit gracefully when dataset/creditcard.csv is missing."""
    missing = tmp_path / "creditcard.csv"
    exit_code = cli_main(["--evaluate", "--dataset", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Dataset not found" in captured.out
