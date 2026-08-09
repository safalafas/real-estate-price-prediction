# Real Estate Price Prediction

This project trains a Random Forest regression model and provides a basic Streamlit form for estimating a property's sale price.

## Dataset

`data/final.csv` contains 1,860 rows. The target is `price`; the remaining 13 columns are model features. The file has no missing values.

## Model

The app uses `RandomForestRegressor` with 200 trees and absolute-error splitting. Data is divided into an 80/20 train-test split stratified by the condo indicator.

## Folder structure

```text
app.py
data/final.csv
src/data.py
src/preprocessing.py
src/model.py
src/decorators.py
src/utils.py
logs/app.log
requirements.txt
```

## Installation and run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Prediction workflow

The app loads the CSV, trains and caches the model, creates a feature row from the form values, and displays the predicted price.

## Logging and errors

Important function calls and failures are written to `logs/app.log`. Missing files, missing columns, invalid property age, and prediction failures are shown with a friendly Streamlit error.

