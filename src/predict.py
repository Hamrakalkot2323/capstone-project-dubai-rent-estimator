"""Prediction helpers for the rental model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def predict_rent(details: dict[str, str | int | float], model_path: str | Path = "models/rent_model.joblib") -> float:
    """Predict annual rent in AED from a property details dictionary."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            "The trained model is missing. Run: python src/train_model.py"
        )
    model = joblib.load(path)
    frame = pd.DataFrame([details])
    prediction = float(model.predict(frame)[0])
    if prediction < 0:
        raise ValueError("The model returned an invalid negative rent estimate.")
    return round(prediction, 2)
