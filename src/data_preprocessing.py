"""Dataset loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


REQUIRED_COLUMNS = [
    "Neighborhood",
    "PropertyType",
    "Bedrooms",
    "Bathrooms",
    "SizeSqFt",
    "AnnualRentAED",
]

NUMERIC_COLUMNS = ["Bedrooms", "Bathrooms", "SizeSqFt"]
CATEGORICAL_COLUMNS = ["Neighborhood", "PropertyType"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the rental dataset."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Rental dataset not found: {csv_path}. "
            "Add a genuine public dataset or use the included labelled synthetic sample."
        )
    frame = pd.read_csv(csv_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    return frame


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and normalize numeric fields."""
    cleaned = frame.copy()
    for column in NUMERIC_COLUMNS + ["AnnualRentAED"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned[
        (cleaned["SizeSqFt"] > 0)
        & (cleaned["AnnualRentAED"] > 0)
        & (cleaned["Bedrooms"] >= 0)
        & (cleaned["Bathrooms"] > 0)
    ]
    cleaned[CATEGORICAL_COLUMNS] = cleaned[CATEGORICAL_COLUMNS].fillna("Unknown")
    if cleaned.empty:
        raise ValueError("No valid rental records remain after cleaning.")
    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Create a training-fitted-only preprocessing pipeline."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )


def dataset_summary(frame: pd.DataFrame) -> dict[str, int | float | str]:
    """Return non-sensitive summary information for display."""
    cleaned = clean_dataset(frame)
    return {
        "rows": len(cleaned),
        "neighborhood_count": int(cleaned["Neighborhood"].nunique()),
        "property_type_count": int(cleaned["PropertyType"].nunique()),
        "median_rent_aed": float(cleaned["AnnualRentAED"].median()),
    }
