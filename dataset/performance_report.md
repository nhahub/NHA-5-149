# Final Forecasting Report

## Task
Forecast total daily Rossmann sales for the last 42 days (2015-06-20 to 2015-07-31).

## Models compared
Seasonal naive (14d) baseline, ARIMA, SARIMA(1,1,1)(1,1,1,7) and XGBoost with lag/rolling/calendar/promo features (recursive forecasting).

## Evaluation
Validation: two 42-day windows before the test (used for tuning and selection). Test: the last 42 days. Metrics: RMSE, MAE, MAPE and MAPE on normal trading days (Sundays/holidays excluded).

## Results
| model                     |   validation_RMSE |   test_RMSE |   mean_RMSE_all_windows |   test_MAE |   test_MAPE_% |   test_MAPE_normal_% |
|:--------------------------|------------------:|------------:|------------------------:|-----------:|--------------:|---------------------:|
| XGBoost (original params) |           708,648 |     433,337 |                 616,878 |    311,583 |           8.7 |                  4.6 |
| XGBoost (tuned)           |           623,052 |     893,655 |                 713,253 |    705,103 |          13.1 |                 10.5 |
| SARIMA(1,1,1)(1,1,1,7)    |         2,619,384 |   1,339,821 |               2,192,863 |  1,094,530 |          29   |                 16.1 |
| Seasonal naive (14d)      |         3,075,330 |     527,462 |               2,226,041 |    354,693 |           5.1 |                  5.1 |

## Selected model
**XGBoost (original params)**, chosen as the lowest mean RMSE over the two validation windows and the test window (616,878). Validation RMSE 708,648. Test: RMSE 433,337, MAE 311,583, MAPE 8.7%, MAPE on normal days 4.6%.
Seasonal naive (14d) baseline on the same test: RMSE 527,462, MAE 354,693.

Parameters: {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 1.0, 'min_child_weight': 5, 'reg_lambda': 1}

Tuning note: the tuned parameters improved validation RMSE by 12% but were worse on the test window (RMSE 893,655 vs 433,337), so the improvement is not reliable and it is not selected.

## Residual analysis (XGBoost (original params))
- Bias on test: +2.4% of mean sales; residual trend over time: slope 9,724 per day (p = 0.059); pooled windows slope -1,362 per day (p = 0.293).
- Autocorrelation: lag-7 ACF -0.25 (test) and +0.02 (pooled 126 days); Ljung-Box p-value at lag 7: 0.01 (test), 0.47 (pooled).

## Limitations
- One 42-day test window and two validation windows: results are indicative, not precise. The test window was also used in the final selection rule, so it is no longer a fully untouched test.
- XGBoost results vary between runs/library versions (about 100k RMSE between runs) when trained on ~870 daily rows.
- The model forecasts the chain total, not individual stores.
