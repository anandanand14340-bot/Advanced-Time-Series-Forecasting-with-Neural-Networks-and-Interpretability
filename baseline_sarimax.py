"""baseline_sarimax.py

A simple SARIMAX baseline using statsmodels.
This script demonstrates fitting a seasonal ARIMA with exogenous variables and producing forecasts.
"""

import pandas as pd
import numpy as np
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_data(path):
    df = pd.read_csv(path, parse_dates=['timestamp']).sort_values('timestamp')
    return df

def train_evaluate():
    df = load_data('data/synthetic_nonlinear_timeseries_10000.csv')
    n = len(df)
    train_end = int(0.8*n)
    val_end = int(0.9*n)

    train = df.iloc[:train_end]
    test = df.iloc[val_end:]

    # Example SARIMAX order - users should grid-search / auto_arima for best config
    order = (1,0,1)
    seasonal_order = (1,1,1,24)  # daily seasonality for hourly data

    mod = SARIMAX(train['value'], exog=train[['exog']], order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = mod.fit(disp=False, maxiter=50)

    # Forecast horizon = length of test
    forecast = res.get_forecast(steps=len(test), exog=test[['exog']])
    yhat = forecast.predicted_mean.values
    ytrue = test['value'].values

    mae = mean_absolute_error(ytrue, yhat)
    rmse = mean_squared_error(ytrue, yhat, squared=False)
    mape = np.mean(np.abs((ytrue - yhat) / (ytrue + 1e-8))) * 100

    print('SARIMAX results — MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}%'.format(mae, rmse, mape))
    # Save model summary
    with open('baseline_sarimax_summary.txt', 'w') as f:
        f.write(res.summary().as_text())

if __name__ == '__main__':
    train_evaluate()
