import pandas as pd
import pytest

from src.data_preprocessing import clean_dataset, load_dataset


def test_load_dataset(tmp_path):
    path = tmp_path / "rent.csv"
    pd.DataFrame(
        [
            ["Deira", "Apartment", 1, 1, 600, 50000],
        ],
        columns=[
            "Neighborhood",
            "PropertyType",
            "Bedrooms",
            "Bathrooms",
            "SizeSqFt",
            "AnnualRentAED",
        ],
    ).to_csv(path, index=False)
    assert len(load_dataset(path)) == 1


def test_invalid_size_removed():
    frame = pd.DataFrame(
        {
            "Neighborhood": ["Deira", "Deira"],
            "PropertyType": ["Apartment", "Apartment"],
            "Bedrooms": [1, 1],
            "Bathrooms": [1, 1],
            "SizeSqFt": [500, -20],
            "AnnualRentAED": [50000, 60000],
        }
    )
    assert len(clean_dataset(frame)) == 1


def test_missing_required_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Neighborhood": ["Deira"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)
