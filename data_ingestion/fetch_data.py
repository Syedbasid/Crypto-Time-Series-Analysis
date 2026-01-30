import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import datetime
import json

DATA_DIR = Path("data/processed")
META_FILE = Path("data/cache_metadata.json")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CRYPTO_LIST = ["BTC", "ETH", "ADA", "SOL", "XRP", "BNB", "DOGE", "DOT", "LTC"]

def fetch_crypto(symbol, interval="1h", period="2y"):
    print(f"⬇️ Fetching {symbol} ({interval}, {period})")
    df = yf.download(
        f"{symbol}-USD",
        interval=interval,
        period=period,
        progress=False
    )
    df.reset_index(inplace=True)
    return df

def update_metadata(symbol, interval, period):
    key = f"{symbol}_{period}_{interval}"
    meta = {}

    if META_FILE.exists():
        meta = json.load(open(META_FILE))

    meta[key] = {
        "last_updated": datetime.now().isoformat()
    }

    json.dump(meta, open(META_FILE, "w"), indent=4)

def main():
    for crypto in CRYPTO_LIST:
        df = fetch_crypto(crypto)
        file_path = DATA_DIR / f"{crypto}_{'2y'}_{'1h'}.csv"
        df.to_csv(file_path, index=False)
        update_metadata(crypto, "1h", "2y")
        print(f"✅ Saved {file_path} | Rows: {len(df)}\n")

if __name__ == "__main__":
    main()
