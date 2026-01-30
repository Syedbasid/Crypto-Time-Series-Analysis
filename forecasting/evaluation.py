import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from forecasting.models import (
    arima_auto_forecast,
    sarima_forecast,
    prophet_forecast
)

def evaluate_models(series, forecast_days=30):
    results = {}

    train = series[:-forecast_days]
    test = series[-forecast_days:]

    models = {
        "Auto-ARIMA": arima_auto_forecast,
        "SARIMA": sarima_forecast,
        "Prophet": prophet_forecast
    }

    for name, model in models.items():
        try:
            if name == "Prophet":
                idx, fc, _, _ = model(train, periods=forecast_days)
            else:
                idx, fc, _ = model(train, n_periods=forecast_days)

            rmse = np.sqrt(mean_squared_error(test, fc))
            mae = mean_absolute_error(test, fc)

            results[name] = {"RMSE": rmse, "MAE": mae}

        except Exception as e:
            results[name] = {"RMSE": None, "MAE": None}

    return pd.DataFrame(results).T.sort_values("RMSE")
