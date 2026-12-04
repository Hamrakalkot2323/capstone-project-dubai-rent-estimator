"""Train, evaluate, and serialize the rental prediction model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.data_preprocessing import build_preprocessor, clean_dataset, load_dataset
except ModuleNotFoundError:
    from data_preprocessing import build_preprocessor, clean_dataset, load_dataset

RANDOM_SEED = 42


def train_model(
    dataset_path: str | Path,
    model_path: str | Path = "models/rent_model.joblib",
    metrics_path: str | Path = "models/evaluation_metrics.json",
) -> tuple[dict[str, float], int]:
    """Train a RandomForest pipeline and return test metrics."""
    frame = clean_dataset(load_dataset(dataset_path))
    features = frame.drop(columns=["AnnualRentAED"])
    target = frame["AnnualRentAED"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=180,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "R2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(y_test)),
        "training_rows": int(len(y_train)),
    }

    model_file = Path(model_path)
    metrics_file = Path(metrics_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_file)
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, len(frame)


if __name__ == "__main__":
    print(train_model("data/rent_dataset.csv")[0])
