# forecasting/models.py

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import plotly.graph_objects as go

# Statsmodels / Prophet / pmdarima / TensorFlow
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from prophet import Prophet

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler


# LOAD TIME SERIES

def load_series(filepath, column="Close"):
    df = pd.read_csv(filepath)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.set_index("Date")
    else:
        df.index = pd.to_datetime(df.index, errors="coerce")

    df.index.name = "Date"

    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=[column])

    return df[column]



# TRAIN / TEST SPLIT

def train_test_split_series(series, test_size=0.2):
    n = len(series)
    split = int(n * (1 - test_size))
    train = series[:split]
    test = series[split:]
    return train, test



# EVALUATION METRICS (Fixed RMSE)

def evaluate_preds(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    n = min(len(y_true), len(y_pred))
    y_true = y_true[:n]
    y_pred = y_pred[:n]

    # FIX: Manual RMSE (compatible with all sklearn versions)
    rmse = (mean_squared_error(y_true, y_pred)) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)

    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return {"RMSE": float(rmse), "MAE": float(mae), "MAPE(%)": float(mape)}



# PLOT

def plot_series_and_forecast(series, forecast_index, forecast_values, title="Forecast", savepath=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, name="Actual"))
    fig.add_trace(go.Scatter(x=forecast_index, y=forecast_values, name="Forecast"))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price")

    if savepath:
        fig.write_html(savepath)

    fig.show()



# AUTO ARIMA

def arima_auto_forecast(series, n_periods=30, seasonal=False, m=0):
    arr = series.values

    model = pm.auto_arima(
        arr,
        seasonal=seasonal,
        m=m,
        stepwise=True,
        suppress_warnings=True
    )

    forecast = model.predict(n_periods=n_periods)

    last_date = series.index[-1]
    forecast_index = pd.date_range(start=last_date + pd.Timedelta(1, "D"),
                                   periods=n_periods, freq="D")

    return forecast_index, forecast, model



# MANUAL ARIMA

def arima_manual_forecast(series, order=(5, 1, 0), n_periods=30):
    model = SARIMAX(series, order=order, enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)

    pred = fit.get_forecast(steps=n_periods)
    yhat = pred.predicted_mean.values

    idx = pd.date_range(start=series.index[-1] + pd.Timedelta(1, "D"),
                        periods=n_periods, freq="D")

    return idx, yhat, fit



# SARIMA

def sarima_forecast(series, order=(1, 1, 1), seasonal_order=(0, 1, 1, 7), n_periods=30):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)

    pred = fit.get_forecast(steps=n_periods)
    yhat = pred.predicted_mean.values

    idx = pd.date_range(start=series.index[-1] + pd.Timedelta(1, "D"),
                        periods=n_periods, freq="D")

    return idx, yhat, fit



# PROPHET

def prophet_forecast(series, periods=30):
    df = series.reset_index().rename(columns={"Date": "ds", series.name: "y"})

    model = Prophet(daily_seasonality=True, weekly_seasonality=True)
    model.fit(df)

    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)

    last_date = series.index[-1]
    future_fc = forecast[forecast["ds"] > last_date]

    return future_fc["ds"].values, future_fc["yhat"].values, model, forecast



# LSTM Forecast

def build_lstm_model(input_shape=(30, 1), units=64, dropout=0.2):
    model = Sequential([
        LSTM(units, input_shape=input_shape),
        Dropout(dropout),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def make_sequences(values, seq_len=30):
    X, y = [], []
    for i in range(len(values) - seq_len):
        X.append(values[i:i + seq_len])
        y.append(values[i + seq_len])
    return np.array(X), np.array(y)


def lstm_train_predict(series, seq_len=30, epochs=10, batch_size=32, forecast_horizon=30):
    values = series.values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = make_sequences(scaled, seq_len)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_lstm_model(input_shape=(seq_len, 1))
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=1)

    # Predict future
    last_seq = scaled[-seq_len:].reshape(1, seq_len, 1)
    future_preds = []

    seq = last_seq.copy()
    for _ in range(forecast_horizon):
        pred = model.predict(seq)[0]
        future_preds.append(pred)
        seq = np.roll(seq, -1, axis=1)
        seq[0, -1, 0] = pred

    future_preds = np.array(future_preds).reshape(-1, 1)
    future_preds = scaler.inverse_transform(future_preds).flatten()

    idx = pd.date_range(start=series.index[-1] + pd.Timedelta(1, "D"),
                        periods=forecast_horizon, freq="D")

    return {
        "future_index": idx,
        "future_preds": future_preds
    }
