"""Train the Random Forest model and make predictions."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from .decorators import log_function
from .preprocessing import make_prediction_row, split_data


@log_function
def train_model(data):
    """Train the real-estate Random Forest model."""
    x_train, x_test, y_train, y_test = split_data(data)
    model = RandomForestRegressor(
        n_estimators=200,
        criterion="absolute_error",
        random_state=42,
    )
    model.fit(x_train, y_train)
    test_mae = mean_absolute_error(y_test, model.predict(x_test))
    return {"model": model, "test_mae": float(test_mae)}


@log_function
def predict_price(model, values):
    """Predict the price of one property."""
    if values["property_age"] < 0:
        raise ValueError("Property age cannot be negative.")
    return float(model.predict(make_prediction_row(values))[0])
