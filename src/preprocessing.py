"""Prepare real-estate data for training and prediction."""

import pandas as pd
from sklearn.model_selection import train_test_split

from .decorators import log_function


FEATURE_COLUMNS = [
    "year_sold",
    "property_tax",
    "insurance",
    "beds",
    "baths",
    "sqft",
    "year_built",
    "lot_size",
    "basement",
    "popular",
    "recession",
    "property_age",
    "property_type_Condo",
]


@log_function
def split_data(data):
    """Create the stratified 80/20 train-test split."""
    features = data[FEATURE_COLUMNS]
    target = data["price"]
    return train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=features["property_type_Condo"],
        random_state=42,
    )


def make_prediction_row(values):
    """Create one model input row in the correct column order."""
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)
