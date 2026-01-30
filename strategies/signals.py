import pandas as pd

def generate_rsi_signals(df, rsi_col="RSI"):
    df = df.copy()
    df["Signal"] = "Hold"
    df.loc[df[rsi_col] < 30, "Signal"] = "Buy"
    df.loc[df[rsi_col] > 70, "Signal"] = "Sell"
    return df

