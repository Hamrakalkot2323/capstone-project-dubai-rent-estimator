from pathlib import Path

import pytest

from src.predict import predict_rent
from src.train_model import train_model


def test_train_and_predict(tmp_path):
    model = tmp_path / "model.joblib"
    metrics = tmp_path / "metrics.json"
    evaluation, rows = train_model("data/rent_dataset.csv", model, metrics)
    assert rows >= 30
    assert set(evaluation) >= {"MAE", "RMSE", "R2"}

    estimate = predict_rent(
        {
            "Neighborhood": "Deira",
            "PropertyType": "Apartment",
            "Bedrooms": 1,
            "Bathrooms": 1,
            "SizeSqFt": 650,
        },
        model,
    )
    assert estimate > 0


def test_missing_model_handling(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_rent(
            {
                "Neighborhood": "Deira",
                "PropertyType": "Apartment",
                "Bedrooms": 1,
                "Bathrooms": 1,
                "SizeSqFt": 650,
            },
            tmp_path / "missing.joblib",
        )
