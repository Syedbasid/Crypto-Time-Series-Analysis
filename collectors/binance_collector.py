from binance.client import Client
import pandas as pd
from pathlib import Path
import os

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

client = Client("", "")  # No API key required for public data

def fetch_binance_ohlcv(symbol="BTCUSDT", interval="1d"):
    klines = client.get_klines(symbol=symbol, interval=interval)

    df = pd.DataFrame(klines, columns=[
        "open_time","Open","High","Low","Close","Volume",
        "_","_","_","_","_","_"
    ])

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("open_time", inplace=True)

    df = df[["Open","High","Low","Close","Volume"]].astype(float)

    df.to_csv(RAW / f"{symbol}_binance_{interval}.csv")

    print("Downloaded:", symbol, "| Rows:", len(df))
    return df

if __name__ == "__main__":
    df = fetch_binance_ohlcv("BTCUSDT", "1d")
    print(df.head())
