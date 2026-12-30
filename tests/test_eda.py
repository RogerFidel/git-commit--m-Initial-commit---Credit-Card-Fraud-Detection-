"""Unit and integration tests for Phase 2 EDA and visualization modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main as cli_main
from src.data_loader import (
    DatasetNotFoundError,
    EXPECTED_COLUMNS,
    SchemaValidationError,
    load_credit_card_dataset,
)
from src.eda import compute_eda, generate_eda_report
from src.visualizations import generate_all_eda_charts


def _make_schema_test_frame(n_rows: int = 40) -> pd.DataFrame:
    """Create a small in-memory DataFrame matching creditcard.csv schema for unit tests only."""
    rng = np.random.default_rng(42)
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0, 86000, n_rows),
        **{f"V{i}": rng.normal(0.0, 1.0, size=n_rows) for i in range(1, 29)},
        "Amount": np.round(rng.uniform(1.0, 500.0, size=n_rows), 2),
        "Class": np.array([0] * (n_rows - 4) + [1] * 4, dtype=int),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def test_missing_dataset_raises_with_download_instructions(tmp_path: Path) -> None:
    """Missing creditcard.csv must raise DatasetNotFoundError with Kaggle instructions."""
    missing_file = tmp_path / "creditcard.csv"
    with pytest.raises(DatasetNotFoundError) as exc_info:
        load_credit_card_dataset(dataset_path=missing_file)

    message = str(exc_info.value)
    assert "creditcard.csv" in message
    assert "kaggle.com/datasets/mlg-ulb/creditcardfraud" in message


def test_cli_eda_handles_missing_dataset_gracefully(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --eda must exit cleanly with instructions when dataset is absent."""
    missing_file = tmp_path / "creditcard.csv"
    exit_code = cli_main(["--eda", "--dataset", str(missing_file)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Dataset not found" in captured.out
    assert "kaggle" in captured.out.lower()


def test_schema_validation_rejects_missing_columns(tmp_path: Path) -> None:
    """Datasets missing expected columns must raise SchemaValidationError."""
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [0.0], "Amount": [10.0], "Class": [0]}).to_csv(bad_csv, index=False)

    with pytest.raises(SchemaValidationError) as exc_info:
        load_credit_card_dataset(dataset_path=bad_csv)

    assert "missing required columns" in str(exc_info.value).lower()


def test_eda_charts_and_report_pipeline_in_temp_dir(tmp_path: Path) -> None:
    """Verify EDA metrics, all 7 Plotly charts, and report generation on a test fixture."""
    csv_path = tmp_path / "creditcard.csv"
    df_input = _make_schema_test_frame(n_rows=40)
    df_input.to_csv(csv_path, index=False)

    df_loaded = load_credit_card_dataset(dataset_path=csv_path)
    eda = compute_eda(df_loaded, dataset_path=csv_path)

    assert eda.n_rows == 40
    assert eda.n_columns == 31
    assert eda.legitimate_count == 36
    assert eda.fraud_count == 4
    assert eda.fraud_pct == 10.0
    assert eda.total_missing == 0

    charts_dir = tmp_path / "charts"
    reports_dir = tmp_path / "reports"
    chart_paths = generate_all_eda_charts(df_loaded, eda, charts_dir=charts_dir)
    md_path, json_path = generate_eda_report(eda, chart_paths=chart_paths, reports_dir=reports_dir)

    assert len(chart_paths) == 7
    for path in chart_paths:
        assert path.is_file()
        assert path.stat().st_size > 0

    assert md_path.is_file()
    assert json_path.is_file()
    summary_payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary_payload["n_rows"] == 40
    assert summary_payload["fraud_count"] == 4
