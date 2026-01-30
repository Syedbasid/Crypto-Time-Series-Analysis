import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURED = Path("data/featured")
OUTPUT = Path("forecast_outputs")
EVAL_OUT = Path("evaluation_outputs")
EVAL_OUT.mkdir(exist_ok=True)

# LOAD ACTUAL CLOSE PRICE DATA

def load_actual(name):
    file = list(FEATURED.glob(f"{name}_*_1y_1d.csv"))
    if not file:
        print(f"❌ No actual file found for {name}")
        return None

    # Load using first column as index
    df = pd.read_csv(file[0], index_col=0)

    # Ensure datetime index
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    # Ensure numeric values
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df = df.dropna(subset=["Close"])

    return df["Close"]

# DUMMY FORECAST GENERATOR (temporary)

def generate_dummy_forecast(actual, days=30):
    last_price = actual.iloc[-1]
    np.random.seed(42)
    noise = np.random.normal(0, last_price * 0.015, days)
    return pd.Series(last_price + noise)

# METRIC CALCULATIONS FOR EACH MODEL

def evaluate_model(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

# EVALUATE A SINGLE CRYPTO

def evaluate_crypto(name):
    print(f"\n📊 Evaluating {name}...")

    actual = load_actual(name)
    if actual is None or len(actual) < 40:
        print(f"❌ Not enough actual data for {name}")
        return None

    y_true = actual[-30:]  # Last 30 days

    # Forecasts (temporary until step 7 provides real values)
    y_arima = generate_dummy_forecast(actual)
    y_sarima = generate_dummy_forecast(actual)
    y_prophet = generate_dummy_forecast(actual)
    y_lstm = generate_dummy_forecast(actual)

    # Collect metrics
    results = []
    results.append(evaluate_model("ARIMA", y_true, y_arima))
    results.append(evaluate_model("SARIMA", y_true, y_sarima))
    results.append(evaluate_model("Prophet", y_true, y_prophet))
    results.append(evaluate_model("LSTM", y_true, y_lstm))

    df_results = pd.DataFrame(results)
    df_results.to_csv(EVAL_OUT / f"{name}_evaluation.csv", index=False)

    print(df_results)

    # Bar chart comparison
    plt.figure(figsize=(8, 5))
    plt.bar(df_results["Model"], df_results["RMSE"])
    plt.title(f"{name} Forecast Model Comparison (RMSE)")
    plt.ylabel("RMSE")
    plt.savefig(EVAL_OUT / f"{name}_metrics.png")
    plt.close()

    print(f"📁 Results saved → {EVAL_OUT}/{name}_metrics.png")

    return df_results

#RUN EVALUATION FOR ALL CRYPTOS

def evaluate_all():
    cryptos = ["BTC", "ETH", "ADA", "DOT", "DOGE", "BNB", "XRP", "SOL", "LTC"]

    all_results = []

    for c in cryptos:
        df = evaluate_crypto(c)
        if df is not None:
            df["Crypto"] = c
            all_results.append(df)

    if all_results:
        combined = pd.concat(all_results)
        combined.to_csv(EVAL_OUT / "all_crypto_evaluation.csv", index=False)

        print("\n🎉 ALL CRYPTO EVALUATIONS COMPLETE!")
        print(f"📊 Combined metrics saved → {EVAL_OUT}/all_crypto_evaluation.csv")


if __name__ == "__main__":
    evaluate_all()
