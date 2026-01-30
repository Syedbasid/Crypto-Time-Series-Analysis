import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import plotly.graph_objects as go

PROCESSED = Path("data/processed")

#   FIXED & CLEANED DATA LOADER

def load_crypto(file_name):
    path = PROCESSED / file_name

    # Read raw CSV
    df = pd.read_csv(path)

    # Identify date column or index
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.set_index("Date")
    else:
        df.index = pd.to_datetime(df.index, errors="coerce")

    df.index.name = "Date"

    # Convert OHLCV columns to numeric
    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove any rows with missing Close
    df = df.dropna(subset=["Close"])

    return df


#  PRICE PLOT

def plot_close_price(df, name):
    plt.figure(figsize=(10, 4))
    plt.plot(df["Close"], label=f"{name} Close Price")
    plt.title(f"{name} Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"visuals/{name}_close_price.png")
    plt.show()

# MOVING AVERAGES PLOT

def plot_moving_averages(df, name):
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    plt.figure(figsize=(10, 4))
    plt.plot(df["Close"], label="Close", linewidth=1)
    plt.plot(df["MA20"], label="20-day MA")
    plt.plot(df["MA50"], label="50-day MA")
    plt.title(f"{name} Moving Averages")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"visuals/{name}_moving_averages.png")
    plt.show()

# VOLATILITY PLOT

def plot_volatility(df, name):
    df["Returns"] = df["Close"].pct_change()
    df["Volatility"] = df["Returns"].rolling(20).std()

    plt.figure(figsize=(10, 4))
    plt.plot(df["Volatility"], label="20-day Volatility", color="red")
    plt.title(f"{name} Volatility")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"visuals/{name}_volatility.png")
    plt.show()

# CANDLESTICK CHART

def plot_candlestick(df, name):
    fig = go.Figure(data=[
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"]
        )
    ])

    fig.update_layout(title=f"{name} Candlestick Chart")
    fig.write_html(f"visuals/{name}_candlestick.html")
    fig.show()

# CORRELATION HEATMAP ACROSS CRYPTOS

def crypto_correlation(crypto_files):
    dfs = {}

    for file in crypto_files:
        name = file.split("_")[0]  # BTC, ETH, ADA...
        data = pd.read_csv(PROCESSED / file)

        # Ensure datetime index
        if "Date" in data.columns:
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
            data = data.set_index("Date")
        else:
            data.index = pd.to_datetime(data.index)

        # Ensure Close is numeric
        data["Close"] = pd.to_numeric(data["Close"], errors="coerce")

        data = data.dropna(subset=["Close"])
        dfs[name] = data["Close"]

    combined = pd.DataFrame(dfs)
    corr = combined.corr()

    plt.figure(figsize=(9, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", linewidths=0.5)
    plt.title("Cryptocurrency Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("visuals/crypto_correlation_heatmap.png")
    plt.show()

# MAIN

def main():

    print("\n📊 Running EDA...")

    # Run EDA for ALL processed 1-year data files
    one_year_files = list(PROCESSED.glob("*_1y_1d.csv"))

    if not one_year_files:
        print("❌ No 1-year CSV files found in data/processed/")
        return

    for file in one_year_files:
        name = file.stem.replace(".csv", "")
        short_name = name.split("_")[0]  # BTC, ETH, ADA...

        print(f"➡ Analyzing {short_name} ({file.name})")

        df = load_crypto(file.name)

        plot_close_price(df, short_name)
        plot_moving_averages(df, short_name)
        plot_volatility(df, short_name)
        plot_candlestick(df, short_name)

    # Correlation across all cryptos
    crypto_correlation([f.name for f in one_year_files])

    print("\n🎉 EDA Complete! All visuals saved in /visuals folder.\n")


if __name__ == "__main__":
    main()
