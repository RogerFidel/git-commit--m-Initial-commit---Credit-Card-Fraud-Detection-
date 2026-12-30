"""Dataset loading, schema validation, and missing-data guidance for FRAUDGUARD AI."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import PATHS

EXPECTED_PCA_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
EXPECTED_COLUMNS: tuple[str, ...] = ("Time", *EXPECTED_PCA_FEATURES, "Amount", "Class")
TARGET_COLUMN: str = "Class"
CLASS_LABELS: dict[int, str] = {0: "Legitimate", 1: "Fraudulent"}

KAGGLE_DATASET_URL: str = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
KAGGLE_DATASET_SLUG: str = "mlg-ulb/creditcardfraud"


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the required creditcard.csv dataset is missing."""


class SchemaValidationError(ValueError):
    """Raised when the loaded dataset does not match the expected schema."""


def format_download_instructions(dataset_path: Path | None = None) -> str:
    """Return actionable instructions to obtain the Kaggle Credit Card Fraud dataset."""
    target_path = dataset_path or (PATHS.dataset / "creditcard.csv")
    return (
        "Dataset not found.\n"
        f"Expected file: {target_path}\n\n"
        "How to download the official Kaggle Credit Card Fraud Detection dataset:\n"
        f"  1. Visit: {KAGGLE_DATASET_URL}\n"
        "  2. Download and extract the archive (creditcardfraud.zip).\n"
        f"  3. Place 'creditcard.csv' at:\n     {target_path}\n\n"
        "Or using the Kaggle CLI (with ~/.kaggle/kaggle.json configured):\n"
        f"  kaggle datasets download -d {KAGGLE_DATASET_SLUG} "
        f"-p \"{target_path.parent}\" --unzip"
    )


def validate_schema(
    df: pd.DataFrame,
    expected_columns: Iterable[str] = EXPECTED_COLUMNS,
) -> None:
    """Validate that required columns, non-empty rows, and target labels are present."""
    if df.empty:
        raise SchemaValidationError("Loaded dataset contains 0 rows.")

    required = list(expected_columns)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"Dataset is missing required columns: {', '.join(missing)}"
        )

    non_null_targets = set(df[TARGET_COLUMN].dropna().unique().tolist())
    invalid_targets = non_null_targets - {0, 1}
    if invalid_targets:
        raise SchemaValidationError(
            f"Unexpected values in '{TARGET_COLUMN}': {sorted(invalid_targets)}. "
            "Expected only 0 (Legitimate) and 1 (Fraudulent)."
        )

    feature_cols = [col for col in EXPECTED_COLUMNS if col != TARGET_COLUMN]
    non_numeric = [
        col
        for col in feature_cols
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise SchemaValidationError(
            f"Non-numeric values detected in feature columns: {', '.join(non_numeric)}"
        )

    inf_cols = [col for col in feature_cols if np.isinf(df[col].to_numpy(dtype=float)).any()]
    if inf_cols:
        raise SchemaValidationError(
            f"Infinity (+/-inf) values detected in feature columns: {', '.join(inf_cols)}"
        )


def discover_dataset_csv(dataset_dir: Path | None = None) -> Path:
    """Inspect the dataset directory and return the active transaction CSV path.

    Prefers ``creditcard.csv`` when present; otherwise selects the first CSV file
    found inside ``dataset_dir`` (sorted alphabetically).
    """
    target_dir = Path(dataset_dir) if dataset_dir is not None else PATHS.dataset
    preferred = target_dir / "creditcard.csv"
    if preferred.is_file():
        return preferred

    if target_dir.is_dir():
        candidates = sorted(p for p in target_dir.glob("*.csv") if p.is_file())
        if candidates:
            return candidates[0]

    raise DatasetNotFoundError(format_download_instructions(preferred))


def load_credit_card_dataset(
    dataset_path: Path | None = None,
    validate: bool = True,
) -> pd.DataFrame:
    """Load the credit card transaction dataset from disk.

    Raises:
        DatasetNotFoundError: If no CSV file exists at dataset_path or in dataset/.
        SchemaValidationError: If validate=True and schema checks fail.
    """
    if dataset_path is not None:
        resolved_path = Path(dataset_path)
        if not resolved_path.is_file():
            raise DatasetNotFoundError(format_download_instructions(resolved_path))
    else:
        resolved_path = discover_dataset_csv()

    try:
        df = pd.read_csv(resolved_path)
    except pd.errors.EmptyDataError as exc:
        raise SchemaValidationError(
            f"Dataset file is empty or contains no parseable header: {resolved_path}"
        ) from exc
    except pd.errors.ParserError as exc:
        raise SchemaValidationError(
            f"Dataset CSV is malformed and could not be parsed ({resolved_path}): {exc}"
        ) from exc

    if validate:
        validate_schema(df)
    return df
