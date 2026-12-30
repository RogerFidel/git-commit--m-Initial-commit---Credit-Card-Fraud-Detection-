"""Model evaluation, diagnostic analytics, and reporting for FRAUDGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import BRAND, PATHS
from src.models import (
    ISOLATION_FOREST_FILENAME,
    MODEL_FILENAMES,
    ModelEvaluationResult,
    RANDOM_FOREST_FILENAME,
    TrainingPipelineResult,
    _build_supervised_specs,
    evaluate_predictions,
    load_model,
    predict_isolation_forest,
    predict_supervised_model,
    save_comparison_reports,
)
from src.preprocessing import PreprocessedData
from src.visualizations import MUTED_TEXT, PALETTE, apply_brand_layout

MODEL_CHART_COLORS: dict[str, str] = {
    "isolation_forest": PALETTE.cyan,
    "random_forest_smote": PALETTE.success_green,
    "logistic_regression_smote": PALETTE.electric_blue,
    "decision_tree_smote": "#F59E0B",
    "xgboost_smote": "#A855F7",
    "lightgbm_smote": "#EC4899",
}


@dataclass(frozen=True)
class EvaluationArtifactBundle:
    """Computed evaluation metrics and saved Phase 5 output paths."""

    if_evaluation: ModelEvaluationResult
    rf_evaluation: ModelEvaluationResult
    test_fraud_rate: float
    majority_baseline_accuracy: float
    chart_paths: dict[str, Path]
    report_path: Path
    evaluations: dict[str, ModelEvaluationResult] = field(default_factory=dict)


def create_confusion_matrix_chart(
    eval_result: ModelEvaluationResult,
    accent_color: str,
) -> go.Figure:
    """Create an annotated 2x2 confusion matrix Plotly heatmap."""
    cm = eval_result.confusion_matrix
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]

    z_counts = np.array([[tn, fp], [fn, tp]], dtype=int)
    row_totals = z_counts.sum(axis=1, keepdims=True)
    z_pct = np.divide(
        z_counts,
        np.where(row_totals == 0, 1, row_totals),
        dtype=float,
    ) * 100.0

    labels = [
        [f"TN: {tn:,}<br>({z_pct[0, 0]:.2f}%)", f"FP: {fp:,}<br>({z_pct[0, 1]:.2f}%)"],
        [f"FN: {fn:,}<br>({z_pct[1, 0]:.2f}%)", f"TP: {tp:,}<br>({z_pct[1, 1]:.2f}%)"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_pct,
            x=["Predicted Legitimate (0)", "Predicted Fraudulent (1)"],
            y=["Actual Legitimate (0)", "Actual Fraudulent (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": PALETTE.soft_white},
            colorscale=[[0.0, PALETTE.midnight_blue], [0.5, PALETTE.electric_blue], [1.0, accent_color]],
            zmin=0.0,
            zmax=100.0,
            colorbar={"title": "Row %", "tickfont": {"color": PALETTE.soft_white}},
            hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_brand_layout(
        fig,
        f"Confusion Matrix — {eval_result.model_name}",
        (
            f"Precision: {eval_result.precision:.4f} · Recall: {eval_result.recall:.4f} · "
            f"F1: {eval_result.f1_score:.4f} · Evaluated on {eval_result.test_samples:,} test samples"
        ),
        height=500,
    )


def create_roc_curve_chart(
    y_test: pd.Series | np.ndarray,
    if_scores: np.ndarray,
    rf_scores: np.ndarray,
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    extra_evaluations: dict[str, ModelEvaluationResult] | None = None,
    extra_scores: dict[str, np.ndarray] | None = None,
) -> go.Figure:
    """Create comparative ROC curves across all evaluated models."""
    y_arr = np.asarray(y_test, dtype=int)
    fig = go.Figure()

    series_items: list[tuple[str, ModelEvaluationResult, np.ndarray]] = [
        ("isolation_forest", if_eval, if_scores),
        ("random_forest_smote", rf_eval, rf_scores),
    ]
    if extra_evaluations and extra_scores:
        for key, ev in extra_evaluations.items():
            if key not in ("isolation_forest", "random_forest_smote") and key in extra_scores:
                series_items.append((key, ev, extra_scores[key]))

    if len(np.unique(y_arr)) > 1:
        for key, ev, scores in series_items:
            fpr, tpr, _ = roc_curve(y_arr, scores)
            auc_label = f"{ev.roc_auc:.4f}" if ev.roc_auc is not None else "N/A"
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{ev.model_name} (ROC-AUC = {auc_label})",
                    line={"color": MODEL_CHART_COLORS.get(key, PALETTE.electric_blue), "width": 2.4},
                    hovertemplate=f"<b>{ev.model_name}</b><br>FPR: %{{x:.4f}}<br>TPR: %{{y:.4f}}<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Random Baseline (AUC = 0.5000)",
            line={"color": MUTED_TEXT, "width": 1.6, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="False Positive Rate (1 - Specificity)", range=[0.0, 1.0])
    fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[0.0, 1.02])
    return apply_brand_layout(
        fig,
        "ROC Curve Comparison",
        "Receiver Operating Characteristic evaluated on identical untouched test data",
    )


def create_pr_curve_chart(
    y_test: pd.Series | np.ndarray,
    if_scores: np.ndarray,
    rf_scores: np.ndarray,
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    extra_evaluations: dict[str, ModelEvaluationResult] | None = None,
    extra_scores: dict[str, np.ndarray] | None = None,
) -> go.Figure:
    """Create comparative Precision-Recall curves across all evaluated models."""
    y_arr = np.asarray(y_test, dtype=int)
    prevalence = float(y_arr.mean()) if len(y_arr) else 0.0
    fig = go.Figure()

    series_items: list[tuple[str, ModelEvaluationResult, np.ndarray]] = [
        ("isolation_forest", if_eval, if_scores),
        ("random_forest_smote", rf_eval, rf_scores),
    ]
    if extra_evaluations and extra_scores:
        for key, ev in extra_evaluations.items():
            if key not in ("isolation_forest", "random_forest_smote") and key in extra_scores:
                series_items.append((key, ev, extra_scores[key]))

    if len(np.unique(y_arr)) > 1:
        for key, ev, scores in series_items:
            prec, rec, _ = precision_recall_curve(y_arr, scores)
            pr_label = f"{ev.pr_auc:.4f}" if ev.pr_auc is not None else "N/A"
            fig.add_trace(
                go.Scatter(
                    x=rec,
                    y=prec,
                    mode="lines",
                    name=f"{ev.model_name} (PR-AUC = {pr_label})",
                    line={"color": MODEL_CHART_COLORS.get(key, PALETTE.electric_blue), "width": 2.4},
                    hovertemplate=f"<b>{ev.model_name}</b><br>Recall: %{{x:.4f}}<br>Precision: %{{y:.4f}}<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"No-Skill Baseline (Fraud Rate = {prevalence:.4f})",
            line={"color": PALETTE.alert_red, "width": 1.6, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="Recall (Fraud Detection Rate)", range=[0.0, 1.0])
    fig.update_yaxes(title_text="Precision (Positive Predictive Value)", range=[0.0, 1.05])
    return apply_brand_layout(
        fig,
        "Precision-Recall Curve Comparison",
        "Critical imbalanced-data diagnostic: evaluates fraud capture vs false-alarm rate",
    )


def create_performance_comparison_chart(
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    all_evaluations: dict[str, ModelEvaluationResult] | None = None,
) -> go.Figure:
    """Create grouped bar chart comparing evaluation metrics across all models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    models_to_plot = (
        list(all_evaluations.items())
        if all_evaluations
        else [("isolation_forest", if_eval), ("random_forest_smote", rf_eval)]
    )

    fig = go.Figure()
    for key, ev in models_to_plot:
        vals = [
            ev.accuracy,
            ev.precision,
            ev.recall,
            ev.f1_score,
            ev.roc_auc or 0.0,
            ev.pr_auc or 0.0,
        ]
        fig.add_trace(
            go.Bar(
                x=metrics,
                y=vals,
                name=ev.model_name,
                marker={"color": MODEL_CHART_COLORS.get(key, PALETTE.electric_blue)},
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{ev.model_name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )

    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score (0.0 – 1.0)", range=[0.0, 1.15])
    fig.update_xaxes(title_text="Evaluation Metric")
    return apply_brand_layout(
        fig,
        "Model Performance Comparison",
        f"Side-by-side metrics across {if_eval.test_samples:,} identical test transactions",
    )


def create_precision_vs_recall_chart(
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    all_evaluations: dict[str, ModelEvaluationResult] | None = None,
) -> go.Figure:
    """Create Precision/Recall/F1 and FP vs FN operational error comparison chart."""
    models_to_plot = (
        list(all_evaluations.items())
        if all_evaluations
        else [("isolation_forest", if_eval), ("random_forest_smote", rf_eval)]
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=(
            "Precision, Recall & F1-Score Trade-Off",
            "Operational Errors: False Positives vs False Negatives",
        ),
    )

    tradeoff_metrics = ["Precision", "Recall", "F1-Score"]
    error_labels = ["False Positives (FP)", "False Negatives (FN)"]

    for key, ev in models_to_plot:
        color = MODEL_CHART_COLORS.get(key, PALETTE.electric_blue)
        tradeoff = [ev.precision, ev.recall, ev.f1_score]
        errors = [ev.confusion_matrix["fp"], ev.confusion_matrix["fn"]]

        fig.add_trace(
            go.Bar(
                x=tradeoff_metrics,
                y=tradeoff,
                name=ev.model_name,
                marker={"color": color},
                text=[f"{v:.3f}" for v in tradeoff],
                textposition="outside",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=error_labels,
                y=errors,
                name=ev.model_name,
                marker={"color": color, "opacity": 0.85},
                text=[f"{v:,}" for v in errors],
                textposition="outside",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score", range=[0.0, 1.15], row=1, col=1)
    fig.update_yaxes(title_text="Transaction Count", row=1, col=2)
    return apply_brand_layout(
        fig,
        "Precision vs Recall & Error Cost Analysis",
        "Balancing customer friction (FP) against missed fraud exposure (FN)",
        height=560,
    )


_create_confusion_matrix_chart = create_confusion_matrix_chart
_create_roc_curve_chart = create_roc_curve_chart
_create_pr_curve_chart = create_pr_curve_chart
_create_performance_comparison_chart = create_performance_comparison_chart
_create_precision_vs_recall_chart = create_precision_vs_recall_chart


def _diagnose_unexpected_performance(
    evaluations: dict[str, ModelEvaluationResult],
) -> list[str]:
    """Generate honest, data-driven diagnostic notes from real observed results."""
    notes: list[str] = []
    if_eval = evaluations.get("isolation_forest")
    rf_eval = evaluations.get("random_forest_smote")

    if if_eval and if_eval.precision < 0.35:
        notes.append(
            f"- Isolation Forest exhibits low precision ({if_eval.precision:.4f}, "
            f"{if_eval.confusion_matrix['fp']:,} false positives) because unsupervised "
            "tree isolation flags unusual legitimate transactions without label-guided boundaries."
        )
    if if_eval and if_eval.recall < 0.60:
        notes.append(
            f"- Isolation Forest misses {if_eval.confusion_matrix['fn']:,} fraudulent cases "
            f"(Recall = {if_eval.recall:.4f}), showing that many fraud cases lie near dense legitimate clusters."
        )
    for key, ev in evaluations.items():
        if key == "isolation_forest":
            continue
        if ev.precision < 0.60:
            notes.append(
                f"- {ev.model_name} shows elevated false positives ({ev.confusion_matrix['fp']:,}, "
                f"Precision = {ev.precision:.4f}), typical of linear/simple boundaries or SMOTE boundary overlap."
            )
    if rf_eval and rf_eval.recall < 0.75:
        notes.append(
            f"- {rf_eval.model_name} recall is {rf_eval.recall:.4f} "
            f"({rf_eval.confusion_matrix['fn']:,} missed frauds); threshold tuning could improve capture."
        )
    if not notes:
        notes.append(
            "- Observed metrics align with expected unsupervised vs. supervised SMOTE benchmark trade-offs."
        )
    return notes


def build_evaluation_report_text(
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    y_test: pd.Series | np.ndarray,
    chart_paths: dict[str, Path],
    all_evaluations: dict[str, ModelEvaluationResult] | None = None,
) -> str:
    """Build the comprehensive evaluation text report strictly from real results."""
    y_arr = np.asarray(y_test, dtype=int)
    n_test = len(y_arr)
    n_fraud = int((y_arr == 1).sum())
    n_legit = int((y_arr == 0).sum())
    fraud_rate = (n_fraud / n_test) if n_test else 0.0
    majority_acc = (n_legit / n_test) if n_test else 0.0

    evaluations = all_evaluations or {
        "isolation_forest": if_eval,
        "random_forest_smote": rf_eval,
    }

    def _fmt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    metrics_rows = []
    cm_blocks = []
    for ev in evaluations.values():
        cm = ev.confusion_matrix
        metrics_rows.append(
            f"{ev.model_name:<26} | {ev.accuracy:<8.4f} | {ev.precision:<9.4f} | "
            f"{ev.recall:<6.4f} | {ev.f1_score:<8.4f} | {_fmt(ev.roc_auc):<7} | {_fmt(ev.pr_auc):<7}"
        )
        cm_blocks.append(
            f"{ev.model_name}:\n"
            f"  TN (Legitimate cleared) : {cm['tn']:,} | FP (Legitimate flagged) : {cm['fp']:,}\n"
            f"  FN (Fraud missed)       : {cm['fn']:,} | TP (Fraud detected)     : {cm['tp']:,}"
        )

    diagnostics = "\n".join(_diagnose_unexpected_performance(evaluations))
    charts_section = "\n".join(f"  - {name}: {path}" for name, path in chart_paths.items())

    return f"""================================================================================
{BRAND.name} — MODEL EVALUATION & PERFORMANCE ANALYTICS REPORT
System: {BRAND.subtitle}
================================================================================

1. TEST DATASET SUMMARY (IDENTICAL UNTOUCHED EVALUATION SPLIT)
--------------------------------------------------------------------------------
Total Test Samples       : {n_test:,}
Legitimate (Class = 0)   : {n_legit:,} ({(1 - fraud_rate) * 100:.4f}%)
Fraudulent (Class = 1)   : {n_fraud:,} ({fraud_rate * 100:.4f}%)
Naive Majority Accuracy  : {majority_acc:.4f} ({majority_acc * 100:.4f}% while catching 0 frauds)

2. OBSERVED MODEL PERFORMANCE METRICS (COMPUTED FROM REAL PREDICTIONS)
--------------------------------------------------------------------------------
Model                      | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC
---------------------------+----------+-----------+--------+----------+---------+-------
{chr(10).join(metrics_rows)}

3. CONFUSION MATRIX BREAKDOWN
--------------------------------------------------------------------------------
{chr(10).join(cm_blocks)}

4. ANALYTICAL INTERPRETATION
--------------------------------------------------------------------------------
A. Why Accuracy Alone Is Misleading
   With a fraud prevalence of {fraud_rate * 100:.4f}%, a trivial model predicting
   Class = 0 for every transaction achieves {majority_acc * 100:.4f}% accuracy while
   having 0.0000 Recall and missing all {n_fraud:,} fraudulent transactions. Therefore,
   Precision, Recall, F1-Score, and especially PR-AUC are essential.

B. Why Fraud Detection Requires Strong Recall
   Every False Negative (FN) represents an undetected fraudulent charge that
   causes direct financial loss, chargeback liability, and compromised cardholder
   security.

C. Why Precision Matters
   Every False Positive (FP) blocks or delays a legitimate cardholder's payment,
   causing customer frustration, merchant drop-off, and manual review overhead.

D. False Positives & False Negatives Trade-Off
   Lowering a fraud threshold increases Recall (fewer FNs) at the expense of
   Precision (more FPs). Production payment systems balance these using risk
   tiers calibrated via the Precision-Recall curve.

E. Model Limitations & Diagnostic Observations
   - Isolation Forest Limitations: Unsupervised anomaly isolation does not use
     fraud labels, is sensitive to contamination, and assumes fraud forms outliers.
   - Supervised SMOTE Limitations: Synthetic oversampling can introduce
     boundary noise in overlapping PCA regions and static thresholds require tuning.
   Observed Diagnostics:
{diagnostics}

5. GENERATED EVALUATION VISUALIZATIONS
--------------------------------------------------------------------------------
{charts_section}
"""


def run_evaluation_pipeline(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    if_eval: ModelEvaluationResult,
    rf_eval: ModelEvaluationResult,
    if_risk_scores: np.ndarray,
    rf_probabilities: np.ndarray,
    charts_dir: Path | None = None,
    reports_dir: Path | None = None,
    all_evaluations: dict[str, ModelEvaluationResult] | None = None,
    all_risk_scores: dict[str, np.ndarray] | None = None,
) -> EvaluationArtifactBundle:
    """Generate all evaluation charts and save model_evaluation.txt."""
    chg_dir = Path(charts_dir) if charts_dir is not None else PATHS.charts
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports
    chg_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    evaluations = all_evaluations or {
        "isolation_forest": if_eval,
        "random_forest_smote": rf_eval,
    }

    chart_specs: dict[str, tuple[str, go.Figure]] = {
        "confusion_matrix_isolation_forest": (
            "confusion_matrix_isolation_forest.html",
            create_confusion_matrix_chart(if_eval, accent_color=PALETTE.cyan),
        ),
        "confusion_matrix_random_forest": (
            "confusion_matrix_random_forest.html",
            create_confusion_matrix_chart(rf_eval, accent_color=PALETTE.success_green),
        ),
        "roc_curve_comparison": (
            "roc_curve_comparison.html",
            create_roc_curve_chart(
                y_test, if_risk_scores, rf_probabilities, if_eval, rf_eval,
                extra_evaluations=all_evaluations, extra_scores=all_risk_scores,
            ),
        ),
        "precision_recall_curve_comparison": (
            "precision_recall_curve_comparison.html",
            create_pr_curve_chart(
                y_test, if_risk_scores, rf_probabilities, if_eval, rf_eval,
                extra_evaluations=all_evaluations, extra_scores=all_risk_scores,
            ),
        ),
        "model_performance_comparison": (
            "model_performance_comparison.html",
            create_performance_comparison_chart(if_eval, rf_eval, all_evaluations=all_evaluations),
        ),
        "precision_vs_recall_comparison": (
            "precision_vs_recall_comparison.html",
            create_precision_vs_recall_chart(if_eval, rf_eval, all_evaluations=all_evaluations),
        ),
    }

    saved_charts: dict[str, Path] = {}
    for key, (filename, fig) in chart_specs.items():
        out_path = chg_dir / filename
        fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
        saved_charts[key] = out_path

    report_path = rep_dir / "model_evaluation.txt"
    report_text = build_evaluation_report_text(
        if_eval=if_eval,
        rf_eval=rf_eval,
        y_test=y_test,
        chart_paths=saved_charts,
        all_evaluations=evaluations,
    )
    report_path.write_text(report_text, encoding="utf-8")

    y_arr = np.asarray(y_test, dtype=int)
    fraud_rate = round(float(y_arr.mean()), 6) if len(y_arr) else 0.0
    majority_acc = round(1.0 - fraud_rate, 6)

    return EvaluationArtifactBundle(
        if_evaluation=if_eval,
        rf_evaluation=rf_eval,
        test_fraud_rate=fraud_rate,
        majority_baseline_accuracy=majority_acc,
        chart_paths=saved_charts,
        report_path=report_path,
        evaluations=evaluations,
    )


def evaluate_from_saved_models(
    preprocessed: PreprocessedData,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> EvaluationArtifactBundle:
    """Load persisted models from ``models/`` and evaluate them on identical X_test."""
    mod_dir = Path(models_dir) if models_dir is not None else PATHS.models
    rep_dir = Path(reports_dir) if reports_dir is not None else PATHS.reports

    if_model = load_model(mod_dir / ISOLATION_FOREST_FILENAME)
    rf_model = load_model(mod_dir / RANDOM_FOREST_FILENAME)

    if_preds, if_scores, if_infer_time = predict_isolation_forest(if_model, preprocessed.X_test)
    rf_preds, rf_probs, rf_infer_time = predict_supervised_model(rf_model, preprocessed.X_test)

    if_eval = evaluate_predictions(
        model_name="Isolation Forest",
        model_type="Unsupervised Anomaly Detection",
        y_true=preprocessed.y_test,
        y_pred=if_preds,
        risk_scores=if_scores,
        train_samples=len(preprocessed.X_train_unsupervised),
        train_seconds=0.0,
        inference_seconds=if_infer_time,
    )
    rf_eval = evaluate_predictions(
        model_name="SMOTE + Random Forest",
        model_type="Supervised Benchmark (SMOTE)",
        y_true=preprocessed.y_test,
        y_pred=rf_preds,
        risk_scores=rf_probs,
        train_samples=len(preprocessed.X_train_smote),
        train_seconds=0.0,
        inference_seconds=rf_infer_time,
    )

    all_evaluations: dict[str, ModelEvaluationResult] = {
        "isolation_forest": if_eval,
        "random_forest_smote": rf_eval,
    }
    all_risk_scores: dict[str, np.ndarray] = {
        "isolation_forest": if_scores,
        "random_forest_smote": rf_probs,
    }

    for key, spec in _build_supervised_specs().items():
        if key == "random_forest_smote":
            continue
        model_path = mod_dir / spec.filename
        if model_path.is_file():
            model = load_model(model_path)
            preds, probs, infer_time = predict_supervised_model(model, preprocessed.X_test)
            all_evaluations[key] = evaluate_predictions(
                model_name=spec.display_name,
                model_type=spec.paradigm,
                y_true=preprocessed.y_test,
                y_pred=preds,
                risk_scores=probs,
                train_samples=len(preprocessed.X_train_smote),
                train_seconds=0.0,
                inference_seconds=infer_time,
            )
            all_risk_scores[key] = probs

    contamination = float(getattr(if_model, "contamination", 0.002))
    save_comparison_reports(all_evaluations, contamination, rep_dir)

    return run_evaluation_pipeline(
        X_test=preprocessed.X_test,
        y_test=preprocessed.y_test,
        if_eval=if_eval,
        rf_eval=rf_eval,
        if_risk_scores=if_scores,
        rf_probabilities=rf_probs,
        charts_dir=charts_dir,
        reports_dir=rep_dir,
        all_evaluations=all_evaluations,
        all_risk_scores=all_risk_scores,
    )


def evaluate_from_training_result(
    preprocessed: PreprocessedData,
    training_result: TrainingPipelineResult,
    charts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> EvaluationArtifactBundle:
    """Run Phase 5 evaluation directly from a Phase 4 TrainingPipelineResult."""
    return run_evaluation_pipeline(
        X_test=preprocessed.X_test,
        y_test=preprocessed.y_test,
        if_eval=training_result.if_evaluation,
        rf_eval=training_result.rf_evaluation,
        if_risk_scores=training_result.if_risk_scores,
        rf_probabilities=training_result.rf_probabilities,
        charts_dir=charts_dir,
        reports_dir=reports_dir,
        all_evaluations=training_result.evaluations or None,
        all_risk_scores=training_result.risk_scores or None,
    )
