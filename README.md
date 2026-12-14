# Bike Rental Demand Prediction

Forecasting hourly and daily bicycle rental demand using Multiple Linear Regression and interpretable feature engineering on the UCI Capital Bikeshare dataset (2011–2012).

## Overview
This project analyzes how weather conditions (temperature, humidity, wind speed), seasonal patterns, and calendar factors (working days, holidays, peak hours) influence bike rental demand.

## Dataset
* **Source:** UCI Bike Sharing Dataset (`hour.csv` and `day.csv`)
* **Records:** 17,389 hourly and daily observations from Capital Bikeshare (Washington, D.C., 2011–2012)
* **Target Variable:** Total rental count (`cnt`)

## Methodology & Models
* **Preprocessing & Features:** One-hot encoding for categorical variables (`season`, `weekday`, `weathersit`), `peak_hour` and `weekend` indicators, correlation analysis, VIF, and LASSO feature selection.
* **Models:** Ordinary Least Squares (OLS) baseline, Ridge and LASSO regression, polynomial regression for nonlinear temperature effects, interaction terms (`workingday * hour`), and log-transformed target modeling.
* **Baselines:** Mean-demand predictor, Simple Linear Regression (temperature only), Decision Tree, and Random Forest.
* **Evaluation:** Chronological split (Train: 2011, Test: 2012), Time-Series Cross-Validation, RMSE, MAE, $R^2$, F-test, and coefficient confidence intervals.

## Project Structure
* `data/` — Raw and processed dataset files
* `notebooks/` — EDA, preprocessing, feature engineering, and modeling notebooks
* `src/` — Reusable scripts for data loading, modeling, and evaluation
* `results/` — Figures and model evaluation metrics
* `paper/` — Research paper outline and draft

## License
Released under the MIT License. Please cite the original UCI Bike Sharing Dataset authors when using the data.
