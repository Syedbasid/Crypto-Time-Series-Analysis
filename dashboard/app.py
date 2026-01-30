
#STREAMLIT CRYPTO DASHBOARD


import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import timedelta
from data.live_data import fetch_live_data

# Forecasting models
from forecasting.models import (
    load_series,
    arima_auto_forecast,
    sarima_forecast,
    prophet_forecast,
    lstm_train_predict
)

#SESSION STATE INITIALIZATION

if "forecast_result" not in st.session_state:
    st.session_state.forecast_result = None

if "forecast_index" not in st.session_state:
    st.session_state.forecast_index = None

if "forecast_ran" not in st.session_state:
    st.session_state.forecast_ran = False


DATA_PROCESSED = Path("data/processed")
st.set_page_config(page_title="📈Cryptocurrency Time Series Analysis", layout="wide")

@st.cache_data(ttl=600)
def read_processed_csv(filename: str) -> pd.DataFrame:
    path = DATA_PROCESSED / filename
    df = pd.read_csv(path)

    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(df.columns[0], axis=1)

    if "Price" in df.columns and "Date" not in df.columns:
        df = df.rename(columns={"Price": "Date"})

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.set_index("Date")
    else:
        try:
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"
        except:
            raise ValueError("Could not parse Date column")

    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_index()
    df = df.dropna(subset=["Close"])
    return df



#SIDEBAR

with st.sidebar:
    st.markdown("## 🛠️ Configuration")

    available_files = sorted([p.name for p in DATA_PROCESSED.glob("*.csv")])
    if not available_files:
        st.error("❌ No processed data files found.")
        st.stop()

    # Build crypto map
    crypto_map = {}
    for fn in available_files:
        key = fn.split("_")[0]
        if key not in crypto_map or "_1y" in fn:
            crypto_map[key] = fn

    crypto_choice_key = st.selectbox("Choose Cryptocurrency", list(crypto_map.keys()))
    crypto_choice = crypto_map[crypto_choice_key]

    time_period = st.selectbox("Select Time Period:", ["1mo", "3mo", "6mo", "1y", "2y"])
    model_choice = st.selectbox(
        "Choose Forecast Model:",
        ["Auto-ARIMA", "SARIMA", "Prophet", "LSTM"])
    use_live_data = st.checkbox(
    "🔴 Use Live Data (CoinGecko)",
    value=False,
    help="If unchecked, cached CSV data will be used"
    )


    
    #LOAD BUTTON (SIDEBAR)
    
    load_trigger = st.button("📥 Load Data")
    st.markdown("---")
    st.markdown("## 💾 Saved Data")
    cached_count = len(list(DATA_PROCESSED.glob("*.csv")))
    st.markdown(f"**Cached datasets:** {cached_count}")

    with st.expander("View cached files"):
        for f in DATA_PROCESSED.glob("*.csv"):
            st.write("📄", f.name)

    st.markdown("---")
    st.markdown("## 🔍 Analysis Features:")
    st.markdown("""
    - Price Trend Analysis  
    - Outlier Detection (IQR Method)  
    - Technical Indicators (RSI, Moving Averages)  
    - Time Series Forecasting  
    - Volatility Analysis  
    """)

    st.markdown("---")
    st.markdown("## 🤖 Models Used:")
    st.markdown("""
    - **ARIMA** (Statistical Modeling)  
    - **SARIMA** (Seasonal ARIMA)  
    - **Prophet** (Facebook Forecasting Tool)  
    - **LSTM** (Deep Learning)  
    """)


# SESSION STATE CONTROLLER

if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False

# If Load Data is clicked → mark session state
if load_trigger:
    st.session_state.data_loaded = True

# SHOW INTRO BEFORE LOAD

if not st.session_state.data_loaded:

    # CENTERED MAIN TITLE
    st.markdown("""
        <h1 style='
            text-align: center;
            color: #12d4b3;
            font-weight: 700;
            margin-top: 10px;
            margin-bottom: 5px;
        '>
            📈Cryptocurrency Time Series Analysis
        </h1>
    """, unsafe_allow_html=True)

    # SUBTITLE
    st.markdown("""
        <p style='
            text-align: center;
            color: #7e8a90;
            margin-top: -10px;
            font-size: 16px;
            margin-bottom: 20px;
        '>
            by Syed Basid S
        </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.info("💡 **Welcome!** This dashboard analyzes cryptocurrency trends using ARIMA, SARIMA, Prophet, and LSTM.")
    st.warning("⚠ Click **Load Data** from the sidebar to begin analysis.")

    st.stop()     # STOP PAGE EXECUTION UNTIL USER LOADS DATA


# FULL DASHBOARD CONTENT SHOWN ONLY AFTER LOAD


# ----- Title -----
st.markdown("""
    <h1 style='
        text-align: center;
        color: #12d4b3;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 5px;
    '>
        Cryptocurrency Time Series Analysis
    </h1>
""", unsafe_allow_html=True)

st.markdown("""
    <p style='
        text-align: center;
        color: #7e8a90;
        margin-top: -10px;
        font-size: 16px;
        margin-bottom: 20px;
    '>
        by Syed Basid S
    </p>
""", unsafe_allow_html=True)

st.divider()

# LOAD DATA

df_full = read_processed_csv(crypto_choice)

def slice_by_period(df, period):
    now = df.index.max()
    if period == "1mo": start = now - pd.DateOffset(months=1)
    elif period == "3mo": start = now - pd.DateOffset(months=3)
    elif period == "6mo": start = now - pd.DateOffset(months=6)
    elif period == "1y": start = now - pd.DateOffset(years=1)
    elif period == "2y": start = now - pd.DateOffset(years=2)
    else: start = df.index.min()
    return df.loc[df.index >= start]

df_used = slice_by_period(df_full, time_period)

st.success(f"✅ Loaded data for **{crypto_choice_key}** ({len(df_used)} records)")
if use_live_data:
    st.info("🔄 Fetching fresh live data from CoinGecko...")
    df_full = fetch_live_data(crypto_choice_key, days=365)
else:
    st.success("📁 Loaded cached data from local CSV")
    df_full = read_processed_csv(crypto_choice)

# Data Overview KPIs + table

st.markdown("## 📊 Data Overview")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

last_close = float(df_used["Close"].iloc[-1])
avg_volume = int(df_used["Volume"].dropna().mean()) if "Volume" in df_used.columns else 0
volatility = float(df_used["Close"].pct_change().std() * last_close)  # approximate dollar volatility
total_return = (df_used["Close"].iloc[-1] / df_used["Close"].iloc[0] - 1) * 100

kpi1.metric("Current Price", f"${last_close:,.2f}", delta=f"{(df_used['Close'].pct_change().iloc[-1]*100):.2f}%")
kpi2.metric("Average Volume", f"{avg_volume:,}")
kpi3.metric("Volatility (Std Dev)", f"${volatility:,.2f}")
kpi4.metric("Total Return", f"{total_return:.2f}%")

with st.expander("📄 View Raw Data (Last 10 Records)"):
    st.dataframe(df_used.tail(10).reset_index(), use_container_width=True)

st.markdown("---")

# Exploratory Data Analysis — Price Trend (Plotly)

st.markdown("## 🔎 Exploratory Data Analysis")
st.markdown("### Price Trend")
fig_price = go.Figure()
fig_price.add_trace(go.Scatter(
    x=df_used.index,
    y=df_used["Close"],
    mode="lines",
    line=dict(color="#12d4b3", width=2.5),
    name="Close Price",
    hovertemplate="%{x|%b %d, %Y}<br>Price: $%{y:,.2f}<extra></extra>"
))
fig_price.update_layout(
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    margin=dict(t=10, b=30, l=60, r=10),
    height=420
)
fig_price.update_xaxes(showgrid=False)
fig_price.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
st.plotly_chart(fig_price, use_container_width=True)

st.markdown("---")

# Outlier Detection (IQR)

st.markdown("## 🧪 Outlier Detection using IQR Method")
col1, col2 = st.columns([1.2, 2])
with col1:
    col_choice = st.selectbox("Select column for outlier detection:", options=["Close", "Volume", "Open", "High", "Low"], index=0)
    detect_btn = st.button("🔎 Detect Outliers", key="detect_outliers")

if detect_btn:
    vals = df_used[col_choice].dropna()
    Q1 = vals.quantile(0.25)
    Q3 = vals.quantile(0.75)
    IQR = Q3 - Q1
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR
    outliers = vals[(vals < lower_fence) | (vals > upper_fence)]

# Left: box plot, Right: scatter plot
    with col2:
        fig_box = go.Figure()
        fig_box.add_trace(go.Box(y=vals, name=col_choice, boxpoints=False, marker_color="#6b65f7"))
        fig_box.update_layout(template="plotly_dark", height=380, margin=dict(t=30, b=30, l=30, r=30))
        st.plotly_chart(fig_box, use_container_width=True)

    right_col = st.columns(1)[0]
    # scatter on the same row below box plot
    scatter_col1, scatter_col2 = st.columns([1.5, 1])
    with scatter_col1:
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=vals.index,
            y=vals.values,
            mode="markers",
            marker=dict(size=8, color="#bfe9ff"),
            name=col_choice
        ))
        if not outliers.empty:
            fig_scatter.add_trace(go.Scatter(
                x=outliers.index,
                y=outliers.values,
                mode="markers",
                marker=dict(size=10, color="crimson", symbol="circle-open"),
                name="Outliers"
            ))
        fig_scatter.update_layout(template="plotly_dark", height=380, margin=dict(t=30, b=30))
        fig_scatter.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
        st.plotly_chart(fig_scatter, use_container_width=True)
else:
    # Before clicking button, show nothing
    st.info("Click **Detect Outliers** to analyze outliers.", icon="🔍")
st.markdown("---")

# PRICE FORECASTING

st.markdown("## 💫 Price Forecasting")
st.markdown("Adjust forecast days below and click **Run Forecasting Models**.")

forecast_days_local = st.slider(
    "Select Forecast Days",
    7, 90, 30,
    key="forecast_days_local"
)

run_forecast_local = st.button("🎯 Run Forecasting Models", key="run_forecasts_local")


# RUN FORECAST ONLY WHEN USER CLICKS BUTTON 
if run_forecast_local:

    st.info("Running forecast... Please wait.")

    df_now = read_processed_csv(crypto_choice)
    df_now = slice_by_period(df_now, time_period)
    series_now = df_now["Close"]

    selected_model = model_choice    # from sidebar

    try:
        if selected_model == "Auto-ARIMA":
            idx, fc, _ = arima_auto_forecast(series_now, n_periods=forecast_days_local)

        elif selected_model == "SARIMA":
            idx, fc, _ = sarima_forecast(series_now, n_periods=forecast_days_local)

        elif selected_model == "Prophet":
            idx, fc, _, _ = prophet_forecast(series_now, periods=forecast_days_local)

        elif selected_model == "LSTM":
            out = lstm_train_predict(
                series_now,
                seq_len=30,
                epochs=5,
                forecast_horizon=forecast_days_local
            )
            idx = out["future_index"]
            fc = out["future_preds"]

        # SAVE TO SESSION STATE (VERY IMPORTANT!)
        st.session_state.forecast_index = idx
        st.session_state.forecast_result = fc
        st.session_state.forecast_ran = True

    except Exception as e:
        st.error(f"Forecasting failed: {e}")
        st.session_state.forecast_ran = False


# ALWAYS SHOW FORECAST IF ALREADY RUN 
if st.session_state.forecast_ran:

    idx = st.session_state.forecast_index
    fc = st.session_state.forecast_result

    df_now = read_processed_csv(crypto_choice)
    df_now = slice_by_period(df_now, time_period)
    series_now = df_now["Close"]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=series_now.index, y=series_now.values,
                                name="Actual", line=dict(color="#12d4b3")))

    if idx is not None and fc is not None:
        fig_fc.add_trace(go.Scatter(
            x=idx,
            y=fc,
            name=f"{model_choice} Forecast",
            line=dict(color="#ffa726", dash="dash")
        ))

    fig_fc.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(t=20, b=30)
    )

    st.plotly_chart(fig_fc, use_container_width=True)

    # table
    if idx is not None and fc is not None:
        df_fc = pd.DataFrame({"Date": idx, "Forecast": np.array(fc).flatten()})
        df_fc["Date"] = pd.to_datetime(df_fc["Date"])
        df_fc = df_fc.set_index("Date")
        st.dataframe(df_fc, use_container_width=True)


st.markdown("---")

# Technical Analysis (4-plot grid)

st.markdown("## 🧮 Technical Analysis")
# ensure necessary columns numeric
df_ta = df_used.copy()
for col in ["Close", "Open", "High", "Low", "Volume"]:
    if col in df_ta.columns:
        df_ta[col] = pd.to_numeric(df_ta[col], errors="coerce")

df_ta = df_ta.dropna(subset=["Close"])

# compute indicators
df_ta["MA7"] = df_ta["Close"].rolling(7).mean()
df_ta["MA30"] = df_ta["Close"].rolling(30).mean()
delta = df_ta["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
rs = gain.rolling(14).mean() / loss.rolling(14).mean()
df_ta["RSI"] = 100 - (100 / (1 + rs))
df_ta["Returns"] = df_ta["Close"].pct_change()
df_ta["Volatility"] = df_ta["Returns"].rolling(20).std() * df_ta["Close"]

# layout 2x2
ma_fig = go.Figure()
ma_fig.add_trace(go.Scatter(x=df_ta.index, y=df_ta["Close"], name="Close", line=dict(color="#0d47a1")))
ma_fig.add_trace(go.Scatter(x=df_ta.index, y=df_ta["MA7"], name="7-day MA", line=dict(color="#ffca28")))
ma_fig.add_trace(go.Scatter(x=df_ta.index, y=df_ta["MA30"], name="30-day MA", line=dict(color="#e53935")))
ma_fig.update_layout(template="plotly_dark", height=360, margin=dict(t=50, b=30))

rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(x=df_ta.index, y=df_ta["RSI"], name="RSI", line=dict(color="#9c27b0")))
rsi_fig.add_hline(y=70, line=dict(color="red", dash="dash"))
rsi_fig.add_hline(y=30, line=dict(color="green", dash="dash"))
rsi_fig.update_layout(template="plotly_dark", height=360, margin=dict(t=50, b=30))

vol_fig = go.Figure()
vol_fig.add_trace(go.Scatter(x=df_ta.index, y=df_ta["Volatility"], name="Volatility", line=dict(color="#d84315")))
vol_fig.update_layout(template="plotly_dark", height=320, margin=dict(t=30, b=30))

returns_fig = go.Figure()
returns_fig.add_trace(go.Bar(x=df_ta.index, y=df_ta["Returns"], marker_color="limegreen", name="Daily Returns"))
returns_fig.update_layout(template="plotly_dark", height=320, margin=dict(t=30, b=30))

# show grid
row1_col1, row1_col2 = st.columns(2)
with row1_col1:
    st.subheader("Moving Averages")
    st.plotly_chart(ma_fig, use_container_width=True)
with row1_col2:
    st.subheader("RSI")
    st.plotly_chart(rsi_fig, use_container_width=True)

row2_col1, row2_col2 = st.columns(2)
with row2_col1:
    st.subheader("Volatility")
    st.plotly_chart(vol_fig, use_container_width=True)
with row2_col2:
    st.subheader("Daily Returns")
    st.plotly_chart(returns_fig, use_container_width=True)

st.markdown("---")

# Feature Correlation Heatmap

st.markdown("## 🧭 Feature Correlation Heatmap")
# prepare features
feat_df = pd.DataFrame({
    "Open": df_ta.get("Open"),
    "High": df_ta.get("High"),
    "Low": df_ta.get("Low"),
    "Close": df_ta.get("Close"),
    "Volume": df_ta.get("Volume"),
    "MA_7": df_ta.get("MA7"),
    "MA_30": df_ta.get("MA30"),
    "RSI": df_ta.get("RSI"),
    "Volatility": df_ta.get("Volatility"),
    "Daily_Return": df_ta.get("Returns")
}).dropna(axis=1, how="all").dropna()

if not feat_df.empty:
    corr = feat_df.corr().round(3)
    fig_heat = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig_heat.update_layout(template="plotly_dark", height=600, margin=dict(t=10, b=40))
    st.plotly_chart(fig_heat, use_container_width=True)
else:
    st.warning("Not enough feature data to compute correlation heatmap.")

st.markdown("---")

# Model Management (Saved Models + Data Management)

st.markdown("## 💾 Model Management")
left_m, right_m = st.columns([2, 1])
with left_m:
    st.subheader("Saved Models")
    # This example doesn't persist models; show placeholder
    st.info("No models saved yet. Run forecasting to save models.", icon="ℹ️")
with right_m:
    st.subheader("Data Management")
    cached_list = list(DATA_PROCESSED.glob("*.csv"))
    st.markdown(f"**Cached datasets:** {len(cached_list)}")
    for f in cached_list:
        st.write("📄", f.name)

st.markdown("<br><br>", unsafe_allow_html=True)
# END
