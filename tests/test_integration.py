"""Phase 7 end-to-end system integration and edge-case QA tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components import NAV_PAGES
from main import main as cli_main
import src.config as src_config
import src.data_loader as src_data_loader
import src.inference as src_inference
from src.config import PATHS, ProjectPaths
from src.data_loader import (
    DatasetNotFoundError,
    EXPECTED_COLUMNS,
    SchemaValidationError,
    discover_dataset_csv,
    load_credit_card_dataset,
)
from src.pipeline import ensure_pipeline_ready
from src.eda import compute_eda, generate_eda_report
from src.evaluation import evaluate_from_training_result
from src.inference import (
    preprocess_for_inference,
    run_batch_fraud_detection,
    validate_inference_dataframe,
)
from src.models import IsolationForestConfig, RandomForestConfig, run_training_pipeline
from src.preprocessing import (
    FEATURE_COLUMNS,
    preprocess_credit_card_data,
    save_preprocessing_artifacts,
)
from src.visualizations import generate_all_eda_charts


def _build_realistic_fixture(n_legit: int = 160, n_fraud: int = 20) -> pd.DataFrame:
    """Build an in-memory transaction dataset strictly for isolated QA integration tests."""
    rng = np.random.default_rng(2026)
    legit_v = rng.normal(0.0, 0.85, size=(n_legit, 28))
    fraud_v = rng.normal(3.0, 0.95, size=(n_fraud, 28))
    v_all = np.vstack([legit_v, fraud_v])
    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 172000.0, n_total),
        **{f"V{i + 1}": v_all[:, i] for i in range(28)},
        "Amount": np.concatenate(
            [
                np.round(rng.uniform(2.0, 120.0, size=n_legit), 2),
                np.round(rng.uniform(250.0, 950.0, size=n_fraud), 2),
            ]
        ),
        "Class": np.array([0] * n_legit + [1] * n_fraud, dtype=int),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def test_edge_cases_empty_malformed_types_and_infinity(tmp_path: Path) -> None:
    """Verify explicit errors on empty CSV, invalid types, infinity values, and missing models."""
    # 1. Empty 0-byte CSV
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="empty"):
        load_credit_card_dataset(dataset_path=empty_csv)

    # 2. Missing file
    with pytest.raises(DatasetNotFoundError):
        load_credit_card_dataset(dataset_path=tmp_path / "nonexistent.csv")

    # 3. Invalid string data type in numeric column
    bad_type_df = _build_realistic_fixture(10, 2)
    bad_type_df["Amount"] = "invalid_amount"
    with pytest.raises(SchemaValidationError, match="numeric"):
        validate_inference_dataframe(bad_type_df)

    # 4. Boolean data type in numeric column
    bool_df = _build_realistic_fixture(10, 2)
    bool_df["V1"] = True
    with pytest.raises(SchemaValidationError, match="numeric"):
        validate_inference_dataframe(bool_df)

    # 5. Infinity (+/-inf) values
    inf_df = _build_realistic_fixture(10, 2)
    inf_df.loc[0, "V3"] = np.inf
    with pytest.raises(SchemaValidationError, match="infinity"):
        validate_inference_dataframe(inf_df)

    # 6. Missing trained models / preprocessor
    valid_df = _build_realistic_fixture(10, 2).loc[:, list(FEATURE_COLUMNS)]
    with pytest.raises(FileNotFoundError):
        run_batch_fraud_detection(valid_df, model_key="isolation_forest", models_dir=tmp_path / "empty_models")


def test_preprocessing_parity_between_training_and_inference(tmp_path: Path) -> None:
    """Dashboard inference preprocessing must match training preprocessing identically."""
    df = _build_realistic_fixture(160, 20)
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

    # Reconstruct raw test slice (plus NaN + extreme negative/high amount edge cases)
    raw_test_rows = df.loc[prep.X_test.index, list(FEATURE_COLUMNS)]
    inferred_scaled = preprocess_for_inference(raw_test_rows, preprocessor_path=models_dir / "preprocessor.joblib")
    assert np.allclose(inferred_scaled.to_numpy(), prep.X_test.to_numpy(), atol=1e-12)

    # Verify unexpected NaN & extreme transaction amounts are handled cleanly without crashing
    edge_batch = raw_test_rows.head(6).copy()
    edge_batch.iloc[0, edge_batch.columns.get_loc("V5")] = np.nan
    edge_batch.iloc[1, edge_batch.columns.get_loc("Amount")] = -25.0
    edge_batch.iloc[2, edge_batch.columns.get_loc("Amount")] = 999999.99

    for key in ("isolation_forest", "random_forest_smote"):
        batch_out = run_batch_fraud_detection(edge_batch, model_key=key, models_dir=models_dir)
        assert batch_out.total_transactions == 6
        assert batch_out.results_df["Prediction"].isin([0, 1]).all()
        csv_export = batch_out.results_df.to_csv(index=False)
        assert "Prediction_Label" in csv_export
        assert "Risk_Tier" in csv_export


def test_end_to_end_populated_pipeline_and_streamlit_dashboard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connect every module end-to-end and verify all 6 populated dashboard pages & interactions."""
    dataset_dir = tmp_path / "dataset"
    models_dir = tmp_path / "models"
    charts_dir = tmp_path / "outputs" / "charts"
    reports_dir = tmp_path / "outputs" / "reports"
    for folder in (dataset_dir, models_dir, charts_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    df = _build_realistic_fixture(160, 20)
    csv_path = dataset_dir / "creditcard.csv"
    df.to_csv(csv_path, index=False)

    # Point PATHS to isolated tmp workspace
    tmp_paths = ProjectPaths(
        root=tmp_path,
        dataset=dataset_dir,
        notebooks=tmp_path / "notebooks",
        models=models_dir,
        src=PATHS.src,
        dashboard=PATHS.dashboard,
        outputs=tmp_path / "outputs",
        charts=charts_dir,
        reports=reports_dir,
        tests=PATHS.tests,
    )
    import dashboard.views.performance as dash_perf

    for mod in (src_config, src_data_loader, src_inference, dash_perf):
        monkeypatch.setattr(mod, "PATHS", tmp_paths)

    # Run complete integrated pipeline: EDA -> Preprocessing -> Training -> Evaluation
    loaded = load_credit_card_dataset(csv_path)
    eda = compute_eda(loaded, dataset_path=csv_path)
    eda_charts = generate_all_eda_charts(loaded, eda, charts_dir=charts_dir)
    generate_eda_report(eda, chart_paths=eda_charts, reports_dir=reports_dir)

    prep = preprocess_credit_card_data(loaded, dataset_path=csv_path)
    save_preprocessing_artifacts(prep, reports_dir=reports_dir, models_dir=models_dir, charts_dir=charts_dir)

    train_res = run_training_pipeline(
        prep,
        if_config=IsolationForestConfig(n_estimators=40, random_state=42),
        rf_config=RandomForestConfig(n_estimators=40, random_state=42),
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    eval_bundle = evaluate_from_training_result(prep, train_res, charts_dir=charts_dir, reports_dir=reports_dir)
    assert eval_bundle.report_path.is_file()

    # Run a batch inference result to populate session_state['last_detection_result']
    batch_res = run_batch_fraud_detection(
        df.loc[:, list(FEATURE_COLUMNS)].head(20),
        model_key="random_forest_smote",
        models_dir=models_dir,
    )

    # Clear Streamlit caches to ensure AppTest uses our isolated tmp workspace cleanly
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()

    at = AppTest.from_file(str(PATHS.dashboard / "app.py"), default_timeout=25)
    at.session_state["last_detection_result"] = batch_res
    at.session_state["recent_predictions"] = [
        {
            "Timestamp": "14:50:00",
            "Source File": "integration_batch.csv",
            "Model": "SMOTE + Random Forest",
            "Records": batch_res.total_transactions,
            "Legitimate": batch_res.legitimate_count,
            "Fraudulent": batch_res.fraud_count,
            "Fraud %": f"{batch_res.fraud_pct:.2f}%",
        }
    ]
    at.run()
    assert not at.exception

    # Verify all 6 populated pages and key interactive widgets
    for page_name, _ in NAV_PAGES:
        btn = next(b for b in at.sidebar.button if b.key == f"nav_{page_name}")
        btn.click().run()
        assert not at.exception, f"Populated page '{page_name}' raised exception: {at.exception}"
        assert at.session_state["active_page"] == page_name

        if page_name == "Transaction Analytics":
            # Interact with class filter selectbox
            sb = next(s for s in at.selectbox if s.key == "analytics_class_filter")
            sb.select("Fraudulent Only (1)").run()
            assert not at.exception

        elif page_name == "Model Performance":
            # Toggle KPI summary radio between both models
            radio = next(r for r in at.radio if r.key == "performance_kpi_selector")
            radio.set_value("Isolation Forest").run()
            assert not at.exception

        elif page_name == "Fraud Detection":
            # Toggle result filter radio
            radio = next(r for r in at.radio if r.key == "detection_result_filter")
            radio.set_value("Fraudulent Only").run()
            assert not at.exception


def test_cli_all_handles_missing_dataset_gracefully(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --all must fail gracefully with instructions when dataset/creditcard.csv is missing."""
    exit_code = cli_main(["--all", "--dataset", str(tmp_path / "creditcard.csv")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Dataset not found" in captured.out


def test_startup_automation_discovers_csv_and_trains_only_missing_models(tmp_path: Path) -> None:
    """Verify ensure_pipeline_ready auto-discovers CSV, runs prep, trains missing models, then reuses them."""
    dataset_dir = tmp_path / "dataset"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "outputs" / "reports"
    charts_dir = tmp_path / "outputs" / "charts"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Non-default filename should still be auto-discovered
    csv_path = dataset_dir / "transactions_sample.csv"
    _build_realistic_fixture(120, 15).to_csv(csv_path, index=False)
    assert discover_dataset_csv(dataset_dir) == csv_path

    # First run: builds preprocessing + all 6 models + evaluation
    first = ensure_pipeline_ready(
        dataset_dir=dataset_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        charts_dir=charts_dir,
        generate_charts=False,
    )
    assert first.dataset_available is True
    assert first.preprocessing_executed is True
    assert len(first.models_trained) == 6
    assert first.evaluation_executed is True

    # Delete only one model to verify selective training of missing models
    (models_dir / "logistic_regression_smote.pkl").unlink()
    second = ensure_pipeline_ready(
        dataset_dir=dataset_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        charts_dir=charts_dir,
        generate_charts=False,
    )
    assert second.preprocessing_executed is False
    assert second.models_trained == ("logistic_regression_smote",)
    assert "isolation_forest" in second.models_loaded

    # Third run: all artifacts exist -> loads everything with zero retraining
    third = ensure_pipeline_ready(
        dataset_dir=dataset_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        charts_dir=charts_dir,
        generate_charts=False,
    )
    assert third.preprocessing_executed is False
    assert third.models_trained == ()
    assert len(third.models_loaded) == 6
