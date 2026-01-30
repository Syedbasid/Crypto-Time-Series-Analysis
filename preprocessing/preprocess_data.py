import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

def preprocess_csv(file_path):
    print(f"\nProcessing: {file_path.name}")

    df = pd.read_csv(file_path)

    # CASE 1: Your broken structure with Price column == Date
    if "Price" in df.columns:
        df = df.rename(columns={"Price": "Date"})

    # CASE 2: Index saved incorrectly as Unnamed column
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])   # drop row index numbers

    # Convert Date column correctly
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Use Date as index
    df = df.set_index("Date")

    # Clean OHLCV columns
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    # Sort by Date
    df = df.sort_index()

    # Save clean CSV
    out_path = PROCESSED / file_path.name
    df.to_csv(out_path)
    print(f"✓ Clean CSV saved: {out_path}")

def preprocess_all():
    csvs = list(RAW.glob("*.csv"))
    if not csvs:
        print("❌ No files found in RAW folder")
        return
    for f in csvs:
        preprocess_csv(f)

if __name__ == "__main__":
    preprocess_all()
