import yfinance as yf
from pathlib import Path
import pandas as pd

# Folder to save downloads
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

# Your crypto list
CRYPTO_TICKERS = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "ADA": "ADA-USD",
    "DOT": "DOT-USD",
    "DOGE": "DOGE-USD",
    "BNB": "BNB-USD",
    "XRP": "XRP-USD",
    "SOL": "SOL-USD",
    "LTC": "LTC-USD"
}

# Time periods you want
PERIODS = ["1mo", "3mo", "6mo", "1y", "2y"]


def download_crypto_period(ticker, period, interval="1d"):
    """
    Download OHLCV for a given crypto and period.
    """
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        print(f"⚠ No data returned for {ticker} ({period})")
        return None

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Save to CSV file
    filename = f"{ticker.replace('-', '_')}_{period}_{interval}.csv"
    filepath = RAW / filename
    df.to_csv(filepath)

    print(f"✓ Saved: {filepath} | Rows: {len(df)}")
    return df


def download_all():
    """
    Download for all cryptos and all periods.
    """
    print("\n🔽 STARTING MULTI-PERIOD CRYPTO DOWNLOAD...\n")

    for name, ticker in CRYPTO_TICKERS.items():
        print(f"\n📌 {name} ({ticker})")
        print("----------------------------------------")

        for period in PERIODS:
            print(f" → Downloading {period} ...")
            download_crypto_period(ticker, period)

    print("\n🎉 ALL DATA DOWNLOADED SUCCESSFULLY!\n")


if __name__ == "__main__":
    download_all()
