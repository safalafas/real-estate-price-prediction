"""Basic Streamlit app for real-estate price prediction."""

import streamlit as st

from src.data import load_data
from src.model import predict_price, train_model
from src.utils import setup_logging


setup_logging()

st.set_page_config(page_title="Real Estate Price Prediction", page_icon="🏠")


@st.cache_data
def get_data():
    """Load the dataset once for input ranges."""
    return load_data()


@st.cache_resource
def get_model(data):
    """Train and cache the model for the Streamlit session."""
    return train_model(data)


def main():
    """Display the prediction form."""
    st.title("Real Estate Price Prediction")
    st.write("Enter property details and estimate the sale price.")

    try:
        data = get_data()
        trained = get_model(data)

        col1, col2 = st.columns(2)
        with col1:
            year_sold = st.selectbox(
                "Year sold", sorted(data["year_sold"].unique()), index=14
            )
            property_tax = st.number_input(
                "Property tax",
                int(data["property_tax"].min()),
                int(data["property_tax"].max()),
                int(data["property_tax"].median()),
            )
            insurance = st.number_input(
                "Insurance",
                int(data["insurance"].min()),
                int(data["insurance"].max()),
                int(data["insurance"].median()),
            )
            beds = st.number_input("Bedrooms", 1, 5, 3)
            baths = st.number_input("Bathrooms", 1, 6, 2)
            sqft = st.number_input(
                "Living area (square feet)",
                int(data["sqft"].min()),
                int(data["sqft"].max()),
                int(data["sqft"].median()),
            )
        with col2:
            year_built = st.number_input(
                "Year built",
                int(data["year_built"].min()),
                int(data["year_built"].max()),
                int(data["year_built"].median()),
            )
            lot_size = st.number_input(
                "Lot size",
                int(data["lot_size"].min()),
                int(data["lot_size"].max()),
                int(data["lot_size"].median()),
            )
            basement = st.selectbox("Basement", [0, 1], format_func=lambda x: "Yes" if x else "No")
            popular = st.selectbox("Popular location", [0, 1], format_func=lambda x: "Yes" if x else "No")
            recession = st.selectbox("Sold during a recession", [0, 1], format_func=lambda x: "Yes" if x else "No")
            condo = st.selectbox("Property type", [0, 1], format_func=lambda x: "Condo" if x else "Bungalow")

        property_age = int(year_sold - year_built)
        if property_age < 0:
            st.warning("Year built cannot be later than year sold.")
        else:
            st.caption(f"Property age: {property_age} years")

        if st.button("Predict price"):
            values = {
                "year_sold": year_sold,
                "property_tax": property_tax,
                "insurance": insurance,
                "beds": beds,
                "baths": baths,
                "sqft": sqft,
                "year_built": year_built,
                "lot_size": lot_size,
                "basement": basement,
                "popular": popular,
                "recession": recession,
                "property_age": property_age,
                "property_type_Condo": condo,
            }
            price = predict_price(trained["model"], values)
            st.success(f"Estimated sale price: ${price:,.0f}")

        st.caption(f"Model: Random Forest | Test MAE: ${trained['test_mae']:,.0f}")
    except Exception as error:
        st.error(f"Unable to make a prediction: {error}")


if __name__ == "__main__":
    main()
