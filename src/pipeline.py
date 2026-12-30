"""Startup pipeline automation for FRAUDGUARD AI.

Automatically checks dataset availability, preprocessing artifacts, and trained
models; loads existing artifacts when present and trains only missing models
when the dataset is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import PATHS
from src.data_loader import DatasetNotFoundError, discover_dataset_csv, load_credit_card_dataset
from src.eda import compute_eda, generate_eda_report
from src.evaluation import evaluate_from_saved_models, evaluate_from_training_result
from src.models import MODEL_FILENAMES, run_training_pipeline
from src.preprocessing import preprocess_credit_card_data, save_preprocessing_artifacts
from src.visualizations import generate_all_eda_charts


@dataclass(frozen=True)
class PipelineReadinessReport:
    """Outcome summary of the automated startup pipeline check."""

    dataset_available: bool
    dataset_path: Path | None
    preprocessing_executed: bool
    models_loaded: tuple[str, ...]
    models_trained: tuple[str, ...]
    evaluation_executed: bool
    error: str | None = None


def ensure_pipeline_ready(
    dataset_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    charts_dir: Path | None = None,
    generate_charts: bool = True,
) -> PipelineReadinessReport:
    """Verify dataset, preprocessing, models, and evaluation; build missing artifacts.

    Never fabricates data when ``dataset/`` contains no valid CSV file.
    """
    ds_dir = Path(dataset_dir) if dataset_dir is not None else PATHS.dataset
    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    chg_dir = Path(charts_dir) if charts_dir is not None else PATHS.charts

    try:
        csv_path = discover_dataset_csv(ds_dir)
    except DatasetNotFoundError as exc:
        return PipelineReadinessReport(
            dataset_available=False,
            dataset_path=None,
            preprocessing_executed=False,
            models_loaded=(),
            models_trained=(),
            evaluation_executed=False,
            error=str(exc),
        )

    preprocessor_path = mod_dir / "preprocessor.joblib"
    prep_info_path = rep_dir / "preprocessing_info.json"
    eda_summary_path = rep_dir / "eda_summary.json"
    comp_json_path = rep_dir / "model_comparison.json"
    eval_txt_path = rep_dir / "model_evaluation.txt"

    existing_models = [
        key for key, fname in MODEL_FILENAMES.items() if (mod_dir / fname).is_file()
    ]
    missing_models = [
        key for key, fname in MODEL_FILENAMES.items() if not (mod_dir / fname).is_file()
    ]

    preprocessing_needed = not (preprocessor_path.is_file() and prep_info_path.is_file())
    eda_needed = not eda_summary_path.is_file()
    eval_needed = not (comp_json_path.is_file() and eval_txt_path.is_file())

    if not preprocessing_needed and not missing_models and not eda_needed and not eval_needed:
        return PipelineReadinessReport(
            dataset_available=True,
            dataset_path=csv_path,
            preprocessing_executed=False,
            models_loaded=tuple(existing_models),
            models_trained=(),
            evaluation_executed=False,
        )

    df = load_credit_card_dataset(csv_path)

    if eda_needed:
        eda = compute_eda(df, dataset_path=csv_path)
        eda_charts = generate_all_eda_charts(df, eda, charts_dir=chg_dir) if generate_charts else []
        generate_eda_report(eda, chart_paths=eda_charts, reports_dir=rep_dir)

    preprocessed = preprocess_credit_card_data(df, dataset_path=csv_path)
    if preprocessing_needed:
        save_preprocessing_artifacts(
            preprocessed,
            reports_dir=rep_dir,
            models_dir=mod_dir,
            charts_dir=chg_dir,
        )

    if missing_models:
        train_res = run_training_pipeline(
            preprocessed=preprocessed,
            models_dir=mod_dir,
            reports_dir=rep_dir,
            skip_existing=True,
        )
        evaluate_from_training_result(
            preprocessed=preprocessed,
            training_result=train_res,
            charts_dir=chg_dir,
            reports_dir=rep_dir,
        )
        eval_executed = True
    elif eval_needed:
        evaluate_from_saved_models(
            preprocessed=preprocessed,
            models_dir=mod_dir,
            charts_dir=chg_dir,
            reports_dir=rep_dir,
        )
        eval_executed = True
    else:
        eval_executed = False

    return PipelineReadinessReport(
        dataset_available=True,
        dataset_path=csv_path,
        preprocessing_executed=preprocessing_needed,
        models_loaded=tuple(existing_models),
        models_trained=tuple(missing_models),
        evaluation_executed=eval_executed,
    )
