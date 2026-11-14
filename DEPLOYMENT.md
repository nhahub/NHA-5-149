Rossmann Sales Forecasting – Deployment Guide

1. Project Requirements

* Python 3.10 or later
* Git
* Internet connection for installing dependencies

2. Clone the Repository

git clone https://github.com/nhahub/NHA-5-149.git
cd NHA-5-149

3. Create a Virtual Environment

python -m venv venv

Activate it on Windows:

.\venv\Scripts\Activate.ps1

4. Install Dependencies

python -m pip install -r requirements.txt

5. Run the Application Locally

Make sure the following files exist:

* app.py
* dataset/forecasting/train_daily.csv
* dataset/forecasting/xgboost_best_model.joblib

Run:

python -m streamlit run app.py

The application will open in your browser. The default local address is:

http://localhost:8501

6. Deploy Using Streamlit Community Cloud

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Sign in using your GitHub account.
4. Select Create app.
5. Choose the project repository and branch.
6. Set the main application file to app.py.
7. Deploy the application.

Make sure requirements.txt, the saved model, and the required training dataset are available in the repository.

7. Input CSV Format

The forecasting application accepts CSV files containing:

Column	Description
Date	Forecast date in YYYY-MM-DD format
Promo	Promotional indicator (0 or 1)
SchoolHoliday	Aggregated school holiday proportion (0–1)
StateHoliday	Aggregated state holiday proportion (0–1)

The forecast must start immediately after the last date in the available training data.

8. Notes

* The application loads the previously trained XGBoost model.
* Model retraining is not required when launching the application.
* Predictions use recursive forecasting based on historical and previously predicted sales.
* The application provides predicted sales, visualizations, and downloadable forecast results.