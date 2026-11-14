# ============================================================
# Rossmann Store Sales Forecasting - Streamlit Application
# ============================================================


# ------------------------------------------------------------
# 1. Import Libraries
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# ------------------------------------------------------------
# 2. Define Project Paths
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset" / "forecasting"

MODEL_PATH = DATA_DIR / "xgboost_best_model.joblib"
TRAIN_PATH = DATA_DIR / "train_daily.csv"


# ------------------------------------------------------------
# 3. Configure Streamlit Page
# ------------------------------------------------------------

st.set_page_config(
    page_title="Rossmann Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Rossmann Store Sales Forecasting")

st.markdown(
    """
    This application uses a trained XGBoost model to forecast
    daily sales based on historical sales and calendar information.
    """
)


# ------------------------------------------------------------
# 4. Define Model Features
# ------------------------------------------------------------

feature_cols = [
    "Year",
    "Month",
    "Day",
    "DayOfYear",
    "WeekOfYear",
    "IsWeekend",
    "DayOfWeek",
    "Promo",
    "SchoolHoliday",
    "StateHoliday",
    "Sales_lag_1",
    "Sales_lag_7",
    "Sales_lag_14",
    "Sales_lag_28",
    "Sales_roll_mean_7",
    "Sales_roll_mean_14"
]


# ------------------------------------------------------------
# 5. Load Saved Model
# ------------------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    return model


# ------------------------------------------------------------
# 6. Load Historical Training Data
# ------------------------------------------------------------

@st.cache_data
def load_training_data():

    train = pd.read_csv(
        TRAIN_PATH,
        index_col="Date",
        parse_dates=True
    )

    train = train.sort_index()

    return train


# Load model and training data

try:

    best_model = load_model()

    train = load_training_data()

    if "Sales" not in train.columns:
        raise ValueError("Sales column is missing from training data.")

    if len(train) < 28:
        raise ValueError("At least 28 historical sales records are required.")

    st.success("Model and historical data loaded successfully!")

except Exception as e:

    st.error(f"Error loading model or data: {e}")

    st.stop()


# ------------------------------------------------------------
# 7. Validate Uploaded Input Data
# ------------------------------------------------------------

def validate_input(data):

    required_cols = [
        "Date",
        "Promo",
        "SchoolHoliday",
        "StateHoliday"
    ]

    # Check required columns

    missing_cols = [
        col for col in required_cols
        if col not in data.columns
    ]

    if missing_cols:

        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    data = data.copy()

    # Convert dates

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    if data["Date"].isnull().any():

        raise ValueError("Invalid or missing dates found.")

    # Check duplicate dates

    if data["Date"].duplicated().any():

        raise ValueError("Duplicate dates are not allowed.")

    # Sort dates

    data = data.sort_values("Date").reset_index(drop=True)

    if data.empty:

        raise ValueError("The uploaded file contains no records.")

    # Convert external features to numeric values

    numeric_cols = [
        "Promo",
        "SchoolHoliday",
        "StateHoliday"
    ]

    for col in numeric_cols:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    if data[numeric_cols].isnull().any().any():

        raise ValueError(
            "Missing or non-numeric values found in input features."
        )

    if not np.isfinite(data[numeric_cols].to_numpy()).all():

        raise ValueError("Input features must contain finite values.")

    # Promo must be 0 or 1

    if not data["Promo"].isin([0, 1]).all():

        raise ValueError("Promo must contain only 0 or 1.")

    # Holiday features are aggregated proportions between 0 and 1

    for col in ["SchoolHoliday", "StateHoliday"]:

        if not data[col].between(0, 1).all():

            raise ValueError(
                f"{col} values must be between 0 and 1."
            )

    # Forecasting must start immediately after training data

    last_train_date = train.index.max()

    expected_start = last_train_date + pd.Timedelta(days=1)

    if data["Date"].iloc[0] != expected_start:

        raise ValueError(
            f"Forecasting must start on {expected_start.date()} "
            "because historical data is available only up to "
            f"{last_train_date.date()}."
        )

    # Dates must be consecutive

    expected_dates = pd.date_range(
        start=data["Date"].iloc[0],
        periods=len(data),
        freq="D"
    )

    if not data["Date"].reset_index(drop=True).equals(
        pd.Series(expected_dates, name="Date")
    ):

        raise ValueError(
            "Dates must be consecutive, with no missing days."
        )

    return data


# ------------------------------------------------------------
# 8. Recursive Forecasting Function
# ------------------------------------------------------------

def generate_forecast(input_data):

    # Start with actual historical sales

    sales_history = train["Sales"].copy()

    predictions = []

    for _, known_row in input_data.iterrows():

        date = known_row["Date"]

        # Use only sales available before this date

        history = sales_history.loc[
            sales_history.index < date
        ]

        # Check sufficient historical data

        if len(history) < 28:

            raise ValueError(
                f"Insufficient historical data for {date.date()}."
            )

        # Build the same features used during model training

        features = {

            "Year": date.year,

            "Month": date.month,

            "Day": date.day,

            "DayOfYear": date.dayofyear,

            "WeekOfYear": int(date.isocalendar().week),

            "IsWeekend": int(date.dayofweek >= 5),

            "DayOfWeek": date.dayofweek + 1,

            "Promo": known_row["Promo"],

            "SchoolHoliday": known_row["SchoolHoliday"],

            "StateHoliday": known_row["StateHoliday"],

            "Sales_lag_1": history.iloc[-1],

            "Sales_lag_7": history.iloc[-7],

            "Sales_lag_14": history.iloc[-14],

            "Sales_lag_28": history.iloc[-28],

            "Sales_roll_mean_7": history.iloc[-7:].mean(),

            "Sales_roll_mean_14": history.iloc[-14:].mean()

        }

        # Arrange features in the original training order

        X_next = pd.DataFrame(
            [features]
        )[feature_cols]

        # Predict sales

        predicted_sales = best_model.predict(X_next)[0]

        predictions.append(predicted_sales)

        # Add prediction to history for the next forecast day

        sales_history.loc[date] = predicted_sales

    # Create forecast results

    forecast_results = pd.DataFrame({

        "Date": input_data["Date"],

        "Predicted_Sales": predictions

    })

    return forecast_results


# ------------------------------------------------------------
# 9. Select Input Method
# ------------------------------------------------------------

st.header("Forecasting Inputs")

input_method = st.radio(
    "Choose how to provide forecasting inputs:",
    [
        "Select Date Range",
        "Upload Batch CSV"
    ],
    horizontal=True
)

forecast_input = None


# ------------------------------------------------------------
# 10. Date Range Input
# ------------------------------------------------------------

if input_method == "Select Date Range":

    st.subheader("Select Forecast Period")

    last_train_date = train.index.max()

    forecast_start = last_train_date + pd.Timedelta(days=1)

    default_end = forecast_start + pd.Timedelta(days=41)

    forecast_end = st.date_input(
        "Select forecast end date:",
        value=default_end.date(),
        min_value=forecast_start.date()
    )

    # Generate CSV template

    if forecast_end >= forecast_start.date():

        dates = pd.date_range(
            start=forecast_start,
            end=pd.Timestamp(forecast_end),
            freq="D"
        )

        template = pd.DataFrame({

            "Date": dates,

            "Promo": np.nan,

            "SchoolHoliday": np.nan,

            "StateHoliday": np.nan

        })

        st.download_button(
            label="Download Input CSV Template",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="forecast_input_template.csv",
            mime="text/csv"
        )

        st.info(
            "Download the template, fill in the Promo, "
            "SchoolHoliday, and StateHoliday columns, "
            "then upload the completed CSV below."
        )

        uploaded_file = st.file_uploader(
            "Upload completed forecast input CSV:",
            type=["csv"],
            key="date_range_upload"
        )

        if uploaded_file is not None:

            try:

                forecast_input = pd.read_csv(uploaded_file)

            except Exception as e:

                st.error(f"Could not read the uploaded file: {e}")


# ------------------------------------------------------------
# 11. Batch CSV Upload
# ------------------------------------------------------------

else:

    st.subheader("Upload Batch Input Data")

    st.write(
        "Upload a CSV file containing Date, Promo, "
        "SchoolHoliday, and StateHoliday."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file:",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        try:

            forecast_input = pd.read_csv(uploaded_file)

        except Exception as e:

            st.error(f"Could not read the uploaded file: {e}")


# ------------------------------------------------------------
# 12. Generate Forecast
# ------------------------------------------------------------

if forecast_input is not None:

    st.subheader("Input Data Preview")

    st.dataframe(
        forecast_input.head(),
        use_container_width=True
    )

    if st.button("Generate Sales Forecast", type="primary"):

        try:

            # Validate uploaded data

            validated_input = validate_input(forecast_input)

            # Generate predictions

            with st.spinner("Generating sales forecasts..."):

                forecast_results = generate_forecast(
                    validated_input
                )

            st.success("Forecast generated successfully!")

            # ------------------------------------------------
            # 13. Display Forecast Summary
            # ------------------------------------------------

            st.header("Forecast Summary")

            total_sales = forecast_results[
                "Predicted_Sales"
            ].sum()

            average_sales = forecast_results[
                "Predicted_Sales"
            ].mean()

            highest_sales = forecast_results[
                "Predicted_Sales"
            ].max()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Predicted Sales",
                f"{total_sales:,.0f}"
            )

            col2.metric(
                "Average Daily Sales",
                f"{average_sales:,.0f}"
            )

            col3.metric(
                "Highest Daily Sales",
                f"{highest_sales:,.0f}"
            )

            # ------------------------------------------------
            # 14. Display Forecast Plot
            # ------------------------------------------------

            st.header("Predicted Sales Trend")

            chart_data = forecast_results.set_index("Date")[
                ["Predicted_Sales"]
            ]

            st.line_chart(chart_data)

            # ------------------------------------------------
            # 15. Display Forecast Results
            # ------------------------------------------------

            st.header("Forecast Results")

            st.dataframe(
                forecast_results,
                use_container_width=True
            )

            # ------------------------------------------------
            # 16. Download Forecast Results
            # ------------------------------------------------

            csv_data = forecast_results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Forecast Results",
                data=csv_data,
                file_name="sales_forecast_results.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Forecasting error: {e}")


# ------------------------------------------------------------
# 17. Application Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "Rossmann Store Sales Forecasting | "
    "Powered by XGBoost and Streamlit"
)