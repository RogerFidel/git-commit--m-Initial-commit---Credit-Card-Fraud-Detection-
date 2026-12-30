"""Entry point for FRAUDGUARD AI — Intelligent Credit Card Fraud Detection System."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from src import __version__
from src.config import BRAND, PATHS
from src.data_loader import (
    DatasetNotFoundError,
    SchemaValidationError,
    load_credit_card_dataset,
)
from src.eda import compute_eda, generate_eda_report
from src.evaluation import evaluate_from_saved_models, evaluate_from_training_result
from src.models import ModelTrainingError, run_training_pipeline
from src.preprocessing import (
    preprocess_credit_card_data,
    save_preprocessing_artifacts,
)
from src.visualizations import generate_all_eda_charts


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fraudguard",
        description=f"{BRAND.name} — {BRAND.subtitle}",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{BRAND.name} v{__version__}",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Display project foundation directories and brand configuration.",
    )
    parser.add_argument(
        "--eda",
        action="store_true",
        help="Run Phase 2 Exploratory Data Analysis and generate charts and reports.",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Run Phase 3 data preprocessing, stratified splitting, and SMOTE.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run Phase 4 model training (Isolation Forest & SMOTE + Random Forest).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run Phase 5 evaluation analytics, charts, and model_evaluation.txt report.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the complete end-to-end pipeline: EDA -> Preprocessing -> Training -> Evaluation.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the FRAUDGUARD AI Streamlit fintech dashboard.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to creditcard.csv (defaults to dataset/creditcard.csv).",
    )
    return parser


def print_foundation_status() -> None:
    """Print verified project paths and brand identity metadata."""
    print(f"{BRAND.name} v{__version__} — {BRAND.subtitle}")
    print(f"Project Root : {PATHS.root}")
    print("Directories  :")
    for directory in PATHS.all_directories():
        state = "OK" if directory.is_dir() else "MISSING"
        print(f"  [{state}] {directory.relative_to(PATHS.root)}")


def run_eda_command(dataset_path: Path | None = None) -> int:
    """Execute the Phase 2 EDA pipeline, handling missing datasets gracefully."""
    try:
        df = load_credit_card_dataset(dataset_path=dataset_path)
    except DatasetNotFoundError as exc:
        print(f"[{BRAND.name}] {exc}")
        return 1
    except SchemaValidationError as exc:
        print(f"[{BRAND.name}] Schema validation error: {exc}")
        return 1

    eda = compute_eda(df, dataset_path=dataset_path)
    chart_paths = generate_all_eda_charts(df, eda)
    md_path, json_path = generate_eda_report(eda, chart_paths=chart_paths)

    print(f"[{BRAND.name}] EDA completed successfully.")
    print(f"  Rows x Columns : {eda.n_rows:,} x {eda.n_columns}")
    print(f"  Missing Values : {eda.total_missing:,}")
    print(f"  Duplicate Rows : {eda.duplicate_rows:,} ({eda.duplicate_pct:.4f}%)")
    print(f"  Legitimate (0) : {eda.legitimate_count:,} ({eda.legitimate_pct:.4f}%)")
    print(f"  Fraudulent (1) : {eda.fraud_count:,} ({eda.fraud_pct:.4f}%)")
    print(f"  Charts Saved   : {len(chart_paths)} files in {PATHS.charts}")
    print(f"  Report (MD)    : {md_path}")
    print(f"  Summary (JSON) : {json_path}")
    return 0


def run_preprocess_command(dataset_path: Path | None = None) -> int:
    """Execute Phase 3 preprocessing, SMOTE resampling, and artifact saving."""
    try:
        df = load_credit_card_dataset(dataset_path=dataset_path)
    except DatasetNotFoundError as exc:
        print(f"[{BRAND.name}] {exc}")
        return 1
    except SchemaValidationError as exc:
        print(f"[{BRAND.name}] Schema validation error: {exc}")
        return 1

    preprocessed = preprocess_credit_card_data(df, dataset_path=dataset_path)
    artifacts = save_preprocessing_artifacts(preprocessed)
    meta = preprocessed.metadata
    orig = meta.original_distribution
    before = meta.train_before_smote
    after = meta.train_after_smote

    print(f"[{BRAND.name}] Phase 3 preprocessing completed successfully.")
    print(f"  Original Class Dist : Legitimate={orig.legitimate:,}, Fraudulent={orig.fraudulent:,} (Ratio {orig.imbalance_ratio:,.2f}:1)")
    print(f"  Train Before SMOTE  : Legitimate={before.legitimate:,}, Fraudulent={before.fraudulent:,}")
    print(f"  Train After SMOTE   : Legitimate={after.legitimate:,}, Fraudulent={after.fraudulent:,}")
    print(f"  Unsupervised Train  : {preprocessed.X_train_unsupervised.shape} (unresampled for Isolation Forest)")
    print(f"  Untouched Test Set  : {preprocessed.X_test.shape}")
    print(f"  SMOTE Chart         : {artifacts['smote_distribution_png']}")
    print(f"  Metadata JSON       : {artifacts['preprocessing_info_json']}")
    return 0


def run_train_command(dataset_path: Path | None = None) -> int:
    """Execute Phase 4 model training, comparison, and Joblib persistence."""
    try:
        df = load_credit_card_dataset(dataset_path=dataset_path)
    except DatasetNotFoundError as exc:
        print(f"[{BRAND.name}] {exc}")
        return 1
    except SchemaValidationError as exc:
        print(f"[{BRAND.name}] Schema validation error: {exc}")
        return 1

    preprocessed = preprocess_credit_card_data(df, dataset_path=dataset_path)
    save_preprocessing_artifacts(preprocessed)
    result = run_training_pipeline(preprocessed)

    print(f"[{BRAND.name}] Model training & multi-model comparison complete.")
    print(f"  Identical Test Samples : {result.if_evaluation.test_samples:,}")
    for key, ev in result.evaluations.items():
        print(
            f"  {ev.model_name:<25}: Prec={ev.precision:.4f}, Rec={ev.recall:.4f}, "
            f"F1={ev.f1_score:.4f}, ROC-AUC={ev.roc_auc}, PR-AUC={ev.pr_auc}"
        )
        pkl_key = f"{key}_pkl"
        if pkl_key in result.saved_paths:
            print(f"    Saved -> {result.saved_paths[pkl_key]}")
    return 0


def run_evaluate_command(dataset_path: Path | None = None) -> int:
    """Execute Phase 5 model evaluation using persisted Joblib models."""
    try:
        df = load_credit_card_dataset(dataset_path=dataset_path)
    except DatasetNotFoundError as exc:
        print(f"[{BRAND.name}] {exc}")
        return 1
    except SchemaValidationError as exc:
        print(f"[{BRAND.name}] Schema validation error: {exc}")
        return 1

    preprocessed = preprocess_credit_card_data(df, dataset_path=dataset_path)
    try:
        bundle = evaluate_from_saved_models(preprocessed)
    except (FileNotFoundError, ModelTrainingError) as exc:
        print(f"[{BRAND.name}] Evaluation prerequisite missing: {exc}")
        print("Run `python main.py --train` first to generate trained model artifacts.")
        return 1

    print(f"[{BRAND.name}] Phase 5 evaluation completed successfully.")
    print(f"  Evaluation Report : {bundle.report_path}")
    print(f"  Charts Generated  : {len(bundle.chart_paths)} files in {PATHS.charts}")
    return 0


def run_dashboard_command() -> int:
    """Launch the FRAUDGUARD AI Streamlit dashboard."""
    app_path = PATHS.dashboard / "app.py"
    if not app_path.is_file():
        print(f"[{BRAND.name}] Dashboard entrypoint not found: {app_path}")
        return 1
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    return subprocess.call(cmd)


def run_full_pipeline_command(dataset_path: Path | None = None) -> int:
    """Run the full integrated ML pipeline (EDA -> Preprocessing -> Training -> Evaluation)."""
    try:
        df = load_credit_card_dataset(dataset_path=dataset_path)
    except DatasetNotFoundError as exc:
        print(f"[{BRAND.name}] {exc}")
        return 1
    except SchemaValidationError as exc:
        print(f"[{BRAND.name}] Schema validation error: {exc}")
        return 1

    eda = compute_eda(df, dataset_path=dataset_path)
    eda_charts = generate_all_eda_charts(df, eda)
    eda_md, eda_json = generate_eda_report(eda, chart_paths=eda_charts)

    preprocessed = preprocess_credit_card_data(df, dataset_path=dataset_path)
    prep_artifacts = save_preprocessing_artifacts(preprocessed)
    train_result = run_training_pipeline(preprocessed)
    eval_bundle = evaluate_from_training_result(preprocessed, train_result)

    print(f"[{BRAND.name}] Complete end-to-end pipeline finished successfully.")
    print(f"  EDA Report        : {eda_md} ({len(eda_charts)} charts, JSON: {eda_json})")
    print(f"  SMOTE Chart       : {prep_artifacts['smote_distribution_png']}")
    print(f"  Models Saved      : {len(train_result.evaluations)} models in {PATHS.models}")
    print(f"  Evaluation Report : {eval_bundle.report_path} ({len(eval_bundle.chart_paths)} charts)")
    return 0


def _is_running_under_streamlit() -> bool:
    """Return True when main.py is executed via `streamlit run main.py`."""
    try:
        from streamlit import runtime

        return runtime.exists()
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    """Run the FRAUDGUARD AI command-line interface."""
    if argv is None and _is_running_under_streamlit():
        from dashboard.app import main as run_streamlit_app

        run_streamlit_app()
        return 0

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.all:
        return run_full_pipeline_command(dataset_path=args.dataset)

    if args.eda:
        return run_eda_command(dataset_path=args.dataset)

    if args.preprocess:
        return run_preprocess_command(dataset_path=args.dataset)

    if args.train:
        return run_train_command(dataset_path=args.dataset)

    if args.evaluate:
        return run_evaluate_command(dataset_path=args.dataset)

    if args.dashboard:
        return run_dashboard_command()

    if args.status or (len(sys.argv) == 1 and argv is None):
        print_foundation_status()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    if _is_running_under_streamlit():
        main()
    else:
        raise SystemExit(main())
