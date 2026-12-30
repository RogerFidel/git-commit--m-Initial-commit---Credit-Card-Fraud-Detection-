"""Phase 1 foundation and environment verification tests."""

from pathlib import Path

from src.config import BRAND, PATHS


def test_required_directories_exist() -> None:
    """All required project directories must be present."""
    for directory in PATHS.all_directories():
        assert directory.is_dir(), f"Missing directory: {directory}"


def test_required_root_files_exist() -> None:
    """Core root project files must exist."""
    for filename in ("requirements.txt", "README.md", ".gitignore", "main.py"):
        assert (PATHS.root / filename).is_file(), f"Missing root file: {filename}"


def test_brand_identity_and_palette() -> None:
    """Brand metadata and color palette tokens must match specification."""
    assert BRAND.name == "FRAUDGUARD AI"
    assert BRAND.palette.deep_navy == "#080D1B"
    assert BRAND.palette.midnight_blue == "#101A30"
    assert BRAND.palette.electric_blue == "#3B82F6"
    assert BRAND.palette.cyan == "#22D3EE"
    assert BRAND.palette.success_green == "#10B981"
    assert BRAND.palette.alert_red == "#EF4444"
    assert BRAND.palette.soft_white == "#F8FAFC"


def test_core_ml_dependencies_importable() -> None:
    """Verify key ML, visualization, and dashboard dependencies import cleanly."""
    import imblearn
    import joblib
    import lightgbm
    import matplotlib
    import numpy
    import pandas
    import plotly
    import scipy
    import seaborn
    import sklearn
    import streamlit
    import xgboost
    import yaml

    assert Path(sklearn.__file__).exists()
    assert all(
        module is not None
        for module in (
            imblearn,
            joblib,
            lightgbm,
            matplotlib,
            numpy,
            pandas,
            plotly,
            scipy,
            seaborn,
            streamlit,
            xgboost,
            yaml,
        )
    )
