from datetime import datetime, timedelta
import json
from pathlib import Path

META_FILE = Path("data/cache_metadata.json")

def should_fetch(symbol, period, interval, hours=3):
    key = f"{symbol}_{period}_{interval}"

    if not META_FILE.exists():
        return True

    meta = json.load(open(META_FILE))

    if key not in meta:
        return True

    last_time = datetime.fromisoformat(meta[key]["last_updated"])
    return datetime.now() - last_time > timedelta(hours=hours)
