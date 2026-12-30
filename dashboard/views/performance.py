"""Page 4: Dedicated Model Performance Comparison Page for FRAUDGUARD AI."""

from __future__ import annotations

from typing import Mapping

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.chart_themes import BANK_MODEL_PALETTE, style_banking_figure
from dashboard.components import (
    render_empty_state,
    render_hero_metric_card,
    render_stat_card,
    render_top_navbar,
)
from dashboard.theme import THEME
from src.config import PATHS
from src.data_loader import discover_dataset_csv, load_credit_card_dataset
from src.evaluation import (
    create_confusion_matrix_chart,
    create_performance_comparison_chart,
    create_pr_curve_chart,
    create_precision_vs_recall_chart,
    create_roc_curve_chart,
)
from src.inference import ModelArtifactStatus, PREPROCESSOR_FILENAME
from src.models import (
    ISOLATION_FOREST_FILENAME,
    ModelEvaluationResult,
    ModelTrainingError,
    RANDOM_FOREST_FILENAME,
    _build_supervised_specs,
    evaluate_predictions,
    load_model,
    predict_isolation_forest,
    predict_supervised_model,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    SCALED_COLUMNS,
    _clean_dataframe,
    preprocess_credit_card_data,
)


@st.cache_resource(show_spinner="Evaluating persisted models on untouched test split...")
def _compute_live_evaluation_payload(
    dataset_path_str: str,
    dataset_signature: tuple[int, float],
    models_signature: tuple[tuple[str, bool], ...],
) -> dict:
    """Compute real test-set evaluation artifacts across all persisted models."""
    _ = (dataset_signature, models_signature)
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    df = load_credit_card_dataset(Path(dataset_path_str))
    test_size = 0.2
    random_state = 42
    drop_duplicates = True
    prep_path = PATHS.models / PREPROCESSOR_FILENAME
    if prep_path.is_file():
        bundle = joblib.load(prep_path)
        meta = bundle.get("metadata", {})
        test_size = float(meta.get("test_size", test_size))
        random_state = int(meta.get("random_state", random_state))
        drop_duplicates = bool(meta.get("duplicates_removed", drop_duplicates))

        cleaned_df, _ = _clean_dataframe(df, drop_duplicates=drop_duplicates)
        X = cleaned_df.loc[:, list(FEATURE_COLUMNS)].copy()
        y = cleaned_df["Class"].copy()
        _, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        imputer = bundle["imputer"]
        scaler = bundle["scaler"]
        X_test_imp = pd.DataFrame(imputer.transform(X_test_raw), columns=list(FEATURE_COLUMNS), index=X_test_raw.index)
        ordered_cols = [*SCALED_COLUMNS, *[c for c in FEATURE_COLUMNS if c not in SCALED_COLUMNS]]
        X_test = pd.DataFrame(scaler.transform(X_test_imp), columns=ordered_cols, index=X_test_imp.index).loc[
            :, list(FEATURE_COLUMNS)
        ]
        train_unsup_count = len(y_train)
        train_smote_count = int(meta.get("train_after_smote", {}).get("total", len(y_train) * 2))
    else:
        prep = preprocess_credit_card_data(
            df,
            test_size=test_size,
            random_state=random_state,
            drop_duplicates=drop_duplicates,
        )
        X_test = prep.X_test
        y_test = prep.y_test
        train_unsup_count = len(prep.X_train_unsupervised)
        train_smote_count = len(prep.X_train_smote)

    if_model = load_model(PATHS.models / ISOLATION_FOREST_FILENAME)
    rf_model = load_model(PATHS.models / RANDOM_FOREST_FILENAME)

    if_preds, if_scores, if_infer = predict_isolation_forest(if_model, X_test)
    rf_preds, rf_probs, rf_infer = predict_supervised_model(rf_model, X_test)

    if_eval = evaluate_predictions(
        model_name="Isolation Forest",
        model_type="Unsupervised Anomaly Detection",
        y_true=y_test,
        y_pred=if_preds,
        risk_scores=if_scores,
        train_samples=train_unsup_count,
        train_seconds=0.0,
        inference_seconds=if_infer,
    )
    rf_eval = evaluate_predictions(
        model_name="SMOTE + Random Forest",
        model_type="Supervised Benchmark (SMOTE)",
        y_true=y_test,
        y_pred=rf_preds,
        risk_scores=rf_probs,
        train_samples=train_smote_count,
        train_seconds=0.0,
        inference_seconds=rf_infer,
    )

    evaluations: dict[str, ModelEvaluationResult] = {
        "isolation_forest": if_eval,
        "random_forest_smote": rf_eval,
    }
    risk_scores: dict[str, np.ndarray] = {
        "isolation_forest": if_scores,
        "random_forest_smote": rf_probs,
    }

    for key, spec in _build_supervised_specs().items():
        if key == "random_forest_smote":
            continue
        model_path = PATHS.models / spec.filename
        if model_path.is_file():
            model = load_model(model_path)
            preds, probs, infer = predict_supervised_model(model, X_test)
            evaluations[key] = evaluate_predictions(
                model_name=spec.display_name,
                model_type=spec.paradigm,
                y_true=y_test,
                y_pred=preds,
                risk_scores=probs,
                train_samples=train_smote_count,
                train_seconds=0.0,
                inference_seconds=infer,
            )
            risk_scores[key] = probs

    return {
        "y_test": y_test,
        "if_eval": if_eval,
        "rf_eval": rf_eval,
        "if_scores": if_scores,
        "rf_probs": rf_probs,
        "evaluations": evaluations,
        "risk_scores": risk_scores,
    }


def render_performance_page(
    df: pd.DataFrame | None,
    inventory: Mapping[str, ModelArtifactStatus],
) -> None:
    """Render Page 4: Dedicated Model Performance Comparison Page."""
    render_top_navbar(
        section="Intelligence",
        title="Model Performance Comparison",
        subtitle="Head-to-head evaluation on identical untouched test transactions",
        dataset_rows=len(df) if df is not None else None,
        inventory=inventory,
    )

    models_ready = inventory["isolation_forest"].exists and inventory["random_forest_smote"].exists
    if df is None or not models_ready:
        render_empty_state(
            "Dataset and Trained Models Required",
            "Model evaluation requires a valid CSV dataset inside `dataset/` and trained `.pkl` artifacts inside `models/`.",
            "python main.py --all",
        )
        return

    csv_path = discover_dataset_csv()
    stat = csv_path.stat()
    models_sig = tuple((k, v.exists) for k, v in sorted(inventory.items()))
    try:
        payload = _compute_live_evaluation_payload(str(csv_path), (stat.st_size, stat.st_mtime), models_sig)
    except (FileNotFoundError, ModelTrainingError, ValueError) as exc:
        st.error(f"Unable to evaluate persisted models: {exc}")
        return

    evaluations: dict[str, ModelEvaluationResult] = payload["evaluations"]
    risk_scores: dict[str, np.ndarray] = payload["risk_scores"]
    if_eval: ModelEvaluationResult = payload["if_eval"]
    rf_eval: ModelEvaluationResult = payload["rf_eval"]
    y_test = payload["y_test"]
    if_scores = payload["if_scores"]
    rf_probs = payload["rf_probs"]

    champion = max(evaluations.values(), key=lambda ev: float(ev.pr_auc or 0.0))

    # Top Champion vs Unsupervised Baseline Strip
    h1, h2, h3 = st.columns([1.2, 1.0, 1.0])
    with h1:
        render_hero_metric_card(
            f"Top Ranked · {champion.model_name}",
            f"PR-AUC {champion.pr_auc:.4f}" if champion.pr_auc is not None else f"F1 {champion.f1_score:.4f}",
            f"Precision {champion.precision:.4f} · Recall {champion.recall:.4f} · F1 {champion.f1_score:.4f}",
            "BENCHMARK LEADER",
        )
    with h2:
        render_stat_card(
            "rate",
            "Unsupervised Baseline",
            f"ROC-AUC {if_eval.roc_auc:.4f}" if if_eval.roc_auc is not None else "N/A",
            f"Isolation Forest · Recall {if_eval.recall:.4f} · Precision {if_eval.precision:.4f}",
            THEME["primary"],
        )
    with h3:
        fraud_cnt = int((np.asarray(y_test) == 1).sum())
        render_stat_card(
            "transactions",
            "Identical Test Split",
            f"{len(y_test):,}",
            f"{fraud_cnt:,} actual fraud cases ({(fraud_cnt / len(y_test)) * 100:.4f}%)",
            THEME["secondary"],
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    ordered_keys = ["random_forest_smote", "isolation_forest"] + [
        k for k in evaluations.keys() if k not in ("random_forest_smote", "isolation_forest")
    ]
    model_names = [evaluations[k].model_name for k in ordered_keys]
    selected_name = st.radio(
        "Inspect KPI Breakdown For:",
        options=model_names,
        horizontal=True,
        key="performance_kpi_selector",
    )
    active_eval = next(ev for ev in evaluations.values() if ev.model_name == selected_name)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_stat_card("rate", "Accuracy", f"{active_eval.accuracy:.4f}", f"{active_eval.test_samples:,} test records", THEME["primary"])
    with k2:
        render_stat_card("legitimate", "Precision", f"{active_eval.precision:.4f}", "Positive predictive value", THEME["success"])
    with k3:
        render_stat_card("fraud", "Recall", f"{active_eval.recall:.4f}", "Fraud capture sensitivity", THEME["danger"])
    with k4:
        render_stat_card("transactions", "F1-Score", f"{active_eval.f1_score:.4f}", "Precision/Recall balance", THEME["secondary"])
    with k5:
        roc_val = f"{active_eval.roc_auc:.4f}" if active_eval.roc_auc is not None else "N/A"
        pr_val = f"{active_eval.pr_auc:.4f}" if active_eval.pr_auc is not None else "N/A"
        render_stat_card("warning", "ROC-AUC", roc_val, f"PR-AUC: {pr_val}", THEME["warning"])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    tab_board, tab_curves, tab_cm = st.tabs(
        ["Leaderboard & Trade-Offs", "ROC & Precision-Recall Curves", "Confusion Matrices & Report"]
    )

    with tab_board:
        comparison_rows = [
            {
                "Model": ev.model_name,
                "Paradigm": ev.model_type,
                "Accuracy": ev.accuracy,
                "Precision": ev.precision,
                "Recall": ev.recall,
                "F1-Score": ev.f1_score,
                "ROC-AUC": ev.roc_auc,
                "PR-AUC": ev.pr_auc,
                "TP": ev.confusion_matrix["tp"],
                "FP": ev.confusion_matrix["fp"],
                "FN": ev.confusion_matrix["fn"],
                "TN": ev.confusion_matrix["tn"],
            }
            for ev in evaluations.values()
        ]
        st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

        perf_fig = style_banking_figure(
            create_performance_comparison_chart(if_eval, rf_eval, all_evaluations=evaluations),
            height=460,
        )
        st.plotly_chart(perf_fig, use_container_width=True)

        trade_fig = style_banking_figure(
            create_precision_vs_recall_chart(if_eval, rf_eval, all_evaluations=evaluations),
            height=480,
        )
        st.plotly_chart(trade_fig, use_container_width=True)

    with tab_curves:
        c1, c2 = st.columns(2)
        with c1:
            roc_fig = style_banking_figure(
                create_roc_curve_chart(
                    y_test, if_scores, rf_probs, if_eval, rf_eval,
                    extra_evaluations=evaluations, extra_scores=risk_scores,
                ),
                height=470,
            )
            st.plotly_chart(roc_fig, use_container_width=True)
        with c2:
            pr_fig = style_banking_figure(
                create_pr_curve_chart(
                    y_test, if_scores, rf_probs, if_eval, rf_eval,
                    extra_evaluations=evaluations, extra_scores=risk_scores,
                ),
                height=470,
            )
            st.plotly_chart(pr_fig, use_container_width=True)

    with tab_cm:
        eval_items = list(evaluations.items())
        for idx in range(0, len(eval_items), 2):
            cols = st.columns(2)
            for offset in range(2):
                if idx + offset < len(eval_items):
                    key, ev = eval_items[idx + offset]
                    accent = BANK_MODEL_PALETTE.get(key, THEME["primary"])
                    cm_fig = style_banking_figure(create_confusion_matrix_chart(ev, accent), height=410)
                    cm_fig.update_traces(
                        colorscale=[[0.0, "#EFF6FF"], [0.5, "#93C5FD"], [1.0, accent]],
                        textfont={"color": THEME["text"], "size": 13},
                    )
                    with cols[offset]:
                        st.plotly_chart(cm_fig, use_container_width=True)

        eval_txt = PATHS.reports / "model_evaluation.txt"
        if eval_txt.is_file():
            st.download_button(
                label="Download Full Evaluation Report (model_evaluation.txt)",
                data=eval_txt.read_text(encoding="utf-8"),
                file_name="model_evaluation.txt",
                mime="text/plain",
            )
