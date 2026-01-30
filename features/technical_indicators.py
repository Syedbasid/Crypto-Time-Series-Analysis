import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path("data/processed")
FEATURES = Path("data/features")

FEATURES.mkdir(parents=True, exist_ok=True)

# CLEAN DATA BEFORE INDICATORS
def clean_ohlcv(df):
    ohlcv_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

    for col in ohlcv_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close"])
    return df

# TECHNICAL INDICATORS

def calculate_indicators(df):

    df = clean_ohlcv(df)

    # ---------- Moving Averages ----------
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    # ---------- RSI ----------
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # ---------- MACD ----------
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # ---------- Bollinger Bands ----------
    df["BB_mid"] = df["Close"].rolling(20).mean()
    df["BB_upper"] = df["BB_mid"] + 2 * df["Close"].rolling(20).std()
    df["BB_lower"] = df["BB_mid"] - 2 * df["Close"].rolling(20).std()

    # ---------- ATR ----------
    df["H-L"] = df["High"] - df["Low"]
    df["H-PC"] = abs(df["High"] - df["Close"].shift())
    df["L-PC"] = abs(df["Low"] - df["Close"].shift())

    df["TR"] = df[["H-L", "H-PC", "L-PC"]].max(axis=1)
    df["ATR"] = df["TR"].rolling(14).mean()

    # ---------- OBV ----------
    df["OBV"] = (np.sign(df["Close"].diff()) * df["Volume"]).fillna(0).cumsum()

    # ---------- Returns ----------
    df["Daily_Return"] = df["Close"].pct_change()
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift())

    # ---------- Lag features ----------
    df["Lag1"] = df["Close"].shift(1)
    df["Lag3"] = df["Close"].shift(3)
    df["Lag7"] = df["Close"].shift(7)

    return df

# PROCESS ALL FILES

def process_all_files():
    files = list(PROCESSED.glob("*.csv"))

    if not files:
        print("❌ No processed files found")
        return

    for file in files:
        print(f"\n➜ Processing indicators for {file.name}")

        df = pd.read_csv(file)

        # Ensure datetime index
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")

        df = calculate_indicators(df)

        output_file = FEATURES / file.name
        df.to_csv(output_file)
        print(f"✔ Saved: {output_file}")


if __name__ == "__main__":
    process_all_files()
