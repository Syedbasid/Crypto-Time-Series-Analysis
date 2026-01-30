from pycoingecko import CoinGeckoAPI
import pandas as pd
from pathlib import Path

cg = CoinGeckoAPI()
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

def fetch_coingecko(coin_id="bitcoin", days="max"):
    data = cg.get_coin_market_chart_by_id(id=coin_id, vs_currency="usd", days=days)

    prices = data['prices']  # [timestamp_ms, price]
    df = pd.DataFrame(prices, columns=['timestamp', 'price'])
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)

    df.to_csv(RAW / f"{coin_id}_coingecko_{days}.csv")

    print("Downloaded:", coin_id, "| Rows:", len(df))
    return df

if __name__ == "__main__":
    df = fetch_coingecko("bitcoin", days="365")
    print(df.head())
