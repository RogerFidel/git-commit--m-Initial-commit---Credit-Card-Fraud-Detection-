"""Main Streamlit application entrypoint for FRAUDGUARD AI."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components import NAV_PAGES, render_sidebar_navigation  # noqa: E402
from dashboard.theme import inject_fintech_css  # noqa: E402
from dashboard.views.about import render_about_page  # noqa: E402
from dashboard.views.analytics import render_analytics_page  # noqa: E402
from dashboard.views.detection import render_detection_page  # noqa: E402
from dashboard.views.explorer import render_explorer_page  # noqa: E402
from dashboard.views.home import render_dashboard_page  # noqa: E402
from dashboard.views.performance import render_performance_page  # noqa: E402
from src.config import PATHS  # noqa: E402
from src.data_loader import (  # noqa: E402
    DatasetNotFoundError,
    SchemaValidationError,
    discover_dataset_csv,
    load_credit_card_dataset,
)
from src.eda import EDAResult, compute_eda  # noqa: E402
from src.inference import discover_model_inventory, load_saved_model_comparison  # noqa: E402
from src.pipeline import PipelineReadinessReport, ensure_pipeline_ready  # noqa: E402


def configure_page() -> None:
    """Configure Streamlit page metadata once at the start of a Streamlit run."""
    try:
        st.set_page_config(
            page_title="FRAUDGUARD AI | Intelligent Fraud Detection",
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except st.errors.StreamlitAPIException:
        pass


@st.cache_data(show_spinner="Loading transaction dataset...")
def _load_cached_dataset(dataset_path_str: str, file_signature: tuple[int, float]) -> pd.DataFrame:
    """Load the active dataset CSV once per file modification signature."""
    _ = file_signature
    return load_credit_card_dataset(Path(dataset_path_str))


@st.cache_data(show_spinner=False)
def _compute_cached_eda(dataset_path_str: str, file_signature: tuple[int, float]) -> EDAResult:
    """Compute EDA metrics once per file modification signature."""
    df = _load_cached_dataset(dataset_path_str, file_signature)
    return compute_eda(df, dataset_path=Path(dataset_path_str))


@st.cache_resource(show_spinner="Checking pipeline & training any missing fraud models...")
def _ensure_startup_pipeline(
    dataset_path_str: str,
    file_signature: tuple[int, float],
    models_signature: tuple[tuple[str, bool], ...],
) -> PipelineReadinessReport:
    """Run startup automation once per dataset & model-inventory state."""
    _ = (dataset_path_str, file_signature, models_signature)
    return ensure_pipeline_ready()


def _get_dataset_and_eda() -> tuple[pd.DataFrame | None, EDAResult | None, str | None, PipelineReadinessReport | None]:
    """Discover dataset CSV, ensure pipeline readiness, and load cached dataset + EDA."""
    try:
        csv_path = discover_dataset_csv()
    except DatasetNotFoundError:
        return None, None, None, None

    try:
        stat = csv_path.stat()
        sig = (stat.st_size, stat.st_mtime)
        inv = discover_model_inventory()
        models_sig = tuple((k, v.exists) for k, v in sorted(inv.items()))
        pipeline_status = _ensure_startup_pipeline(str(csv_path), sig, models_sig)
        df = _load_cached_dataset(str(csv_path), sig)
        eda = _compute_cached_eda(str(csv_path), sig)
        return df, eda, None, pipeline_status
    except DatasetNotFoundError:
        return None, None, None, None
    except SchemaValidationError as exc:
        return None, None, f"Dataset validation failed: {exc}", None
    except Exception as exc:
        return None, None, f"Unexpected error initializing pipeline: {exc}", None


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    valid_names = {name for name, _ in NAV_PAGES}
    if "active_page" not in st.session_state or st.session_state["active_page"] not in valid_names:
        st.session_state["active_page"] = "Dashboard"
    if "recent_predictions" not in st.session_state:
        st.session_state["recent_predictions"] = []
    if "last_detection_result" not in st.session_state:
        st.session_state["last_detection_result"] = None


def main() -> None:
    """Run the FRAUDGUARD AI Streamlit application."""
    configure_page()
    _init_session_state()
    inject_fintech_css()

    df, eda, dataset_error, _pipeline_status = _get_dataset_and_eda()
    inventory = discover_model_inventory()
    comparison_data = load_saved_model_comparison()

    selected_page = render_sidebar_navigation(
        active_page=st.session_state["active_page"],
        inventory=inventory,
        dataset_available=df is not None,
    )
    if selected_page != st.session_state["active_page"]:
        st.session_state["active_page"] = selected_page
        st.rerun()

    active_page = st.session_state["active_page"]

    if dataset_error:
        st.error(dataset_error)

    if active_page == "Dashboard":
        render_dashboard_page(df=df, eda=eda, inventory=inventory, comparison_data=comparison_data)
    elif active_page == "Transaction Analytics":
        render_analytics_page(df=df, inventory=inventory)
    elif active_page == "Fraud Detection":
        render_detection_page(inventory=inventory, df=df, comparison_data=comparison_data)
    elif active_page == "Model Performance":
        render_performance_page(df=df, inventory=inventory)
    elif active_page == "Dataset Explorer":
        render_explorer_page(df=df, inventory=inventory)
    elif active_page == "About Project":
        render_about_page(inventory=inventory, dataset_rows=len(df) if df is not None else None)


if __name__ == "__main__":
    main()
