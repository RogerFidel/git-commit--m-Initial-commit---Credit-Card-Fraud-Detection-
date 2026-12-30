"""Tests for Phase 6 inference service and Streamlit dashboard navigation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components import NAV_PAGES
from src.config import PATHS
from src.data_loader import EXPECTED_COLUMNS, SchemaValidationError
from src.inference import (
    discover_model_inventory,
    run_batch_fraud_detection,
    validate_inference_dataframe,
)
from src.models import IsolationForestConfig, RandomForestConfig, run_training_pipeline
from src.preprocessing import (
    FEATURE_COLUMNS,
    preprocess_credit_card_data,
    save_preprocessing_artifacts,
)


def _make_inference_fixture(n_legit: int = 90, n_fraud: int = 10) -> pd.DataFrame:
    """Create a small in-memory DataFrame strictly for unit-testing inference & UI."""
    rng = np.random.default_rng(55)
    legit_v = rng.normal(0.0, 0.9, size=(n_legit, 28))
    fraud_v = rng.normal(3.1, 0.9, size=(n_fraud, 28))
    v_all = np.vstack([legit_v, fraud_v])

    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 86400.0, n_total),
        **{f"V{i + 1}": v_all[:, i] for i in range(28)},
        "Amount": np.concatenate(
            [
                np.round(rng.uniform(5.0, 100.0, size=n_legit), 2),
                np.round(rng.uniform(220.0, 700.0, size=n_fraud), 2),
            ]
        ),
        "Class": np.array([0] * n_legit + [1] * n_fraud, dtype=int),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def test_validate_inference_dataframe_schema_checks() -> None:
    """Schema validator accepts 30 feature columns (with or without Class) and rejects missing ones."""
    df_full = _make_inference_fixture(10, 2)
    validate_inference_dataframe(df_full.loc[:, list(FEATURE_COLUMNS)])

    df_bad = df_full.drop(columns=["V14"])
    with pytest.raises(SchemaValidationError):
        validate_inference_dataframe(df_bad)


def test_batch_fraud_detection_with_persisted_models(tmp_path: Path) -> None:
    """Run batch inference end-to-end against saved preprocessor and both trained models."""
    df = _make_inference_fixture(90, 10)
    prep = preprocess_credit_card_data(df, test_size=0.2, random_state=42)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    charts_dir = tmp_path / "charts"

    save_preprocessing_artifacts(prep, reports_dir=reports_dir, models_dir=models_dir, charts_dir=charts_dir)
    run_training_pipeline(
        prep,
        if_config=IsolationForestConfig(n_estimators=40, random_state=42),
        rf_config=RandomForestConfig(n_estimators=40, random_state=42),
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    inventory = discover_model_inventory(models_dir=models_dir)
    assert inventory["preprocessor"].exists
    assert inventory["isolation_forest"].exists
    assert inventory["random_forest_smote"].exists

    # Score unlabeled feature batch (without Class column)
    batch_input = df.loc[:, list(FEATURE_COLUMNS)].head(25)
    for model_key in ("isolation_forest", "random_forest_smote"):
        batch_res = run_batch_fraud_detection(batch_input, model_key=model_key, models_dir=models_dir)
        assert batch_res.total_transactions == 25
        assert batch_res.legitimate_count + batch_res.fraud_count == 25
        assert "Prediction_Label" in batch_res.results_df.columns
        assert "Risk_Tier" in batch_res.results_df.columns


def test_streamlit_all_navigation_pages_render_without_exceptions() -> None:
    """Verify every sidebar navigation page in dashboard/app.py renders cleanly via AppTest."""
    app_file = PATHS.dashboard / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()

    assert not at.exception
    assert at.session_state["active_page"] == "Dashboard"

    # Click through every navigation button in the sidebar and confirm zero exceptions
    for page_name, _ in NAV_PAGES:
        nav_buttons = [btn for btn in at.sidebar.button if btn.key == f"nav_{page_name}"]
        assert len(nav_buttons) == 1, f"Missing sidebar nav button for {page_name}"
        nav_buttons[0].click().run()
        assert not at.exception, f"Exception raised on page {page_name}: {at.exception}"
        assert at.session_state["active_page"] == page_name


def test_streamlit_main_entrypoint_renders_dashboard() -> None:
    """Verify `streamlit run main.py` renders the dashboard instead of a blank screen."""
    at = AppTest.from_file(str(PATHS.root / "main.py"), default_timeout=20)
    at.run()

    assert not at.exception
    assert at.session_state["active_page"] == "Dashboard"
    assert len(at.sidebar.button) >= len(NAV_PAGES)
