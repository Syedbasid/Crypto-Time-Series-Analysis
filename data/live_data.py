# data/live_data.py

from pycoingecko import CoinGeckoAPI
import pandas as pd

cg = CoinGeckoAPI()

# Map short names to CoinGecko IDs
CRYPTO_MAP = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "ADA": "cardano",
    "SOL": "solana",
    "XRP": "ripple"
}

def fetch_live_data(symbol="BTC", days=365):
    coin_id = CRYPTO_MAP[symbol]

    data = cg.get_coin_market_chart_by_id(
        id=coin_id,
        vs_currency="usd",
        days=days
    )

    prices = data["prices"]  # [timestamp, price]

    df = pd.DataFrame(prices, columns=["timestamp", "Close"])
    df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.drop(columns=["timestamp"])
    df = df.set_index("Date")

    return df
