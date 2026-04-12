"""
stock_analyzer.py  —  LSTM-based Stock Investment Signal Analyzer
Run with:  streamlit run stock_analyzer.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LSTM Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  CUSTOM CSS  (dark terminal / quant-finance aesthetic)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0e1a;
    color: #c8d8e8;
}

/* Header */
h1, h2, h3, h4 {
    font-family: 'Space Mono', monospace !important;
    color: #00e5ff !important;
    letter-spacing: -0.5px;
}
h1 { font-size: 2rem !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1224 0%, #0a0e1a 100%);
    border-right: 1px solid #1e2d45;
}
[data-testid="stSidebar"] h2 {
    font-size: 0.85rem !important;
    color: #00e5ff !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1e2d45;
    border-radius: 8px;
    padding: 12px 16px;
}
[data-testid="stMetricLabel"] { color: #7a94b4 !important; font-size: 0.75rem !important; }
[data-testid="stMetricValue"] { color: #00e5ff !important; font-family: 'Space Mono', monospace !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00e5ff 0%, #0066cc 100%);
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700;
    border: none;
    border-radius: 6px;
    padding: 0.6rem 2rem;
    width: 100%;
    letter-spacing: 1px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(0,229,255,0.3);
}

/* Signal box */
.signal-box {
    border-radius: 12px;
    padding: 28px 32px;
    margin: 20px 0;
    text-align: center;
    font-family: 'Space Mono', monospace;
}
.signal-strong-buy  { background: linear-gradient(135deg,#00c853,#1b5e20); border:2px solid #00e676; }
.signal-buy         { background: linear-gradient(135deg,#43a047,#1b5e20); border:2px solid #69f0ae; }
.signal-hold        { background: linear-gradient(135deg,#f57f17,#e65100); border:2px solid #ffca28; }
.signal-sell        { background: linear-gradient(135deg,#c62828,#7f0000); border:2px solid #ef5350; }
.signal-strong-sell { background: linear-gradient(135deg,#b71c1c,#4a0000); border:2px solid #ff1744; }

.signal-label { font-size: 2.5rem; font-weight: 700; margin-bottom: 8px; }
.signal-prob  { font-size: 1rem; opacity: 0.85; }

/* Tabs / expanders */
[data-testid="stExpander"] {
    background: #111827;
    border: 1px solid #1e2d45;
    border-radius: 8px;
}

/* Slider labels */
.stSlider label { color: #7a94b4 !important; font-size: 0.8rem !important; }

/* Divider */
hr { border-color: #1e2d45 !important; }

/* Info / warning boxes */
.stAlert { border-radius: 8px; }

/* DataFrame */
[data-testid="stDataFrame"] { border: 1px solid #1e2d45; border-radius: 8px; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e2d45; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────
TICKERS = {
    "SPY  – S&P 500 ETF":          "SPY",
    "QQQ  – Nasdaq-100 ETF":       "QQQ",
    "DIA  – Dow Jones ETF":        "DIA",
    "IWM  – Russell 2000 ETF":     "IWM",
    "AAPL – Apple":                "AAPL",
    "MSFT – Microsoft":            "MSFT",
    "TSLA – Tesla":                "TSLA",
    "GOOGL – Alphabet":            "GOOGL",
    "AMZN – Amazon":               "AMZN",
    "NVDA – NVIDIA":               "NVDA",
    "GLD  – Gold ETF":             "GLD",
    "USO  – Oil ETF":              "USO",
    "BRK-B – Berkshire Hathaway":  "BRK-B",
}

PERIOD_MAP = {
    "1 Year":  365,
    "2 Years": 730,
    "5 Years": 1825,
}

PLOTLY_THEME = dict(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#0d1224",
    font=dict(color="#c8d8e8", family="DM Sans"),
    xaxis=dict(gridcolor="#1e2d45", showgrid=True, zeroline=False),
    yaxis=dict(gridcolor="#1e2d45", showgrid=True, zeroline=False),
)

# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 LSTM Stock Analyzer")
    st.markdown("---")

    st.markdown("## ⚙ Data Settings")
    ticker_label = st.selectbox("Ticker", list(TICKERS.keys()), index=0)
    ticker = TICKERS[ticker_label]

    period_label = st.selectbox("Historical Period", list(PERIOD_MAP.keys()), index=1)
    period_days  = PERIOD_MAP[period_label]

    st.markdown("---")
    st.markdown("## 🪟 Window & Signal")
    window_size  = st.slider("Lookback Window (days)", 10, 60, 20, 5)
    forecast_horizon = st.slider("Forecast Horizon (days)", 1, 20, 5, 1)
    buy_threshold = st.slider("BUY Threshold (%)", 0.5, 5.0, 2.0, 0.5)

    st.markdown("---")
    st.markdown("## 🧠 Model Architecture")
    lstm1_units  = st.select_slider("LSTM Layer 1 Units", [32, 64, 128, 256], value=128)
    lstm2_units  = st.select_slider("LSTM Layer 2 Units", [16, 32, 64, 128], value=64)
    dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.3, 0.05)

    st.markdown("---")
    run_btn = st.button("🚀  RUN ANALYSIS")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.7rem;color:#4a6080;line-height:1.6;'>
    ⚠️ <b>Disclaimer</b><br>
    This tool is for <b>educational purposes only</b>.
    It does not constitute financial advice.
    Past model performance does not guarantee future results.
    Always consult a qualified financial advisor before investing.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────
st.markdown(f"# 📈 LSTM Investment Signal Analyzer")
st.markdown(f"*Sequential deep learning for financial time-series classification*")
st.markdown("---")

# ─────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def download_data(ticker: str, days: int) -> pd.DataFrame:
    end   = datetime.today()
    start = end - timedelta(days=days)
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                     end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False)
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    # Strip timezone
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.dropna(inplace=True)
    return df


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)

    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    # ── Candlestick body features ────────────────────────────
    feat["body_size"]  = (c - o).abs()
    feat["body_ratio"] = (c - o).abs() / (h - l + 1e-9)
    feat["upper_shadow"] = h - pd.concat([c, o], axis=1).max(axis=1)
    feat["lower_shadow"] = pd.concat([c, o], axis=1).min(axis=1) - l
    feat["direction"]  = np.where(c >= o, 1.0, -1.0)

    # ── Return features ──────────────────────────────────────
    feat["return_1d"]  = c.pct_change(1)
    feat["return_5d"]  = c.pct_change(5)
    feat["return_10d"] = c.pct_change(10)

    # ── Trend features ───────────────────────────────────────
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    feat["price_vs_sma20"] = (c - sma20) / (sma20 + 1e-9)
    feat["price_vs_sma50"] = (c - sma50) / (sma50 + 1e-9)

    # ── MACD ─────────────────────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    feat["macd"] = ema12 - ema26

    # ── Volatility (20-day rolling std of returns) ───────────
    feat["volatility_20d"] = feat["return_1d"].rolling(20).std()

    # ── Volume feature ───────────────────────────────────────
    vol_ma20 = v.rolling(20).mean()
    feat["volume_ratio"] = v / (vol_ma20 + 1e-9)

    # ── RSI (normalised to [0,1]) ────────────────────────────
    feat["rsi_norm"] = compute_rsi(c, 14) / 100.0

    # ── Extra: ATR ───────────────────────────────────────────
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    feat["atr"] = tr.rolling(14).mean() / (c + 1e-9)

    # ── Extra: Bollinger Band width ──────────────────────────
    bb_std  = c.rolling(20).std()
    feat["bb_width"] = (2 * bb_std) / (sma20 + 1e-9)

    feat.dropna(inplace=True)
    return feat


def make_labels(df: pd.DataFrame, horizon: int, threshold_pct: float) -> pd.Series:
    close  = df["Close"]
    future = close.shift(-horizon)
    ret    = (future - close) / (close + 1e-9)
    return (ret > threshold_pct / 100).astype(int)


def build_sequences(X: np.ndarray, y: np.ndarray, window: int):
    Xs, ys = [], []
    for i in range(window, len(X)):
        Xs.append(X[i - window:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def build_model(n_features: int, n_timesteps: int,
                lstm1: int, lstm2: int, dropout: float) -> tf.keras.Model:
    model = Sequential([
        Input(shape=(n_timesteps, n_features)),
        LSTM(lstm1, return_sequences=True),
        Dropout(dropout),
        LSTM(lstm2, return_sequences=False),
        Dropout(dropout),
        Dense(32, activation="relu"),
        Dropout(dropout / 2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_signal(prob: float):
    if prob >= 0.65:
        return "STRONG BUY",  "signal-strong-buy",  "🟢"
    elif prob >= 0.52:
        return "BUY",         "signal-buy",          "🟩"
    elif prob >= 0.35:
        return "HOLD / WAIT", "signal-hold",         "🟡"
    elif prob >= 0.20:
        return "SELL",        "signal-sell",         "🔴"
    else:
        return "STRONG SELL", "signal-strong-sell",  "🔴"


def explain_signal(signal: str, prob: float, ticker: str,
                   horizon: int, threshold: float) -> str:
    pct = f"{prob*100:.1f}%"
    base = (
        f"The LSTM model assigned a **BUY probability of {pct}** "
        f"for **{ticker}** over the next **{horizon} trading days** "
        f"(threshold: >{threshold:.1f}% gain).\n\n"
    )
    if "STRONG BUY" in signal:
        return base + (
            "The model has **high confidence** that the stock will rise above "
            f"the {threshold:.1f}% threshold. Sequential patterns in recent price "
            "action, momentum indicators, and volume dynamics collectively suggest "
            "bullish continuation. However, markets are unpredictable — confirm "
            "with your own analysis."
        )
    elif "BUY" in signal:
        return base + (
            "The model shows **moderate bullish confidence**. Recent patterns are "
            "leaning positive but not decisively. Consider waiting for additional "
            "confirmation signals before entering."
        )
    elif "HOLD" in signal:
        return base + (
            "The model is **uncertain** — the probability is near the decision "
            "boundary. No clear directional signal. It may be prudent to wait "
            "and observe how the next few sessions develop."
        )
    elif "STRONG SELL" in signal:
        return base + (
            "The model has **high confidence** in a downward move. Multiple "
            "sequential features point to bearish momentum. If you hold this "
            "asset, consider reviewing your risk exposure."
        )
    else:
        return base + (
            "The model leans **bearish** but without strong conviction. "
            "Risk management and stop-losses are advisable."
        )


# ─────────────────────────────────────────────────────────────
#  MAIN PIPELINE (triggered by Run button)
# ─────────────────────────────────────────────────────────────
if not run_btn:
    st.markdown("""
    <div style='text-align:center;padding:80px 0;'>
        <div style='font-size:5rem;'>📡</div>
        <div style='font-family:"Space Mono",monospace;font-size:1.2rem;color:#00e5ff;margin-top:16px;'>
            Configure parameters in the sidebar<br>and press <b>RUN ANALYSIS</b>
        </div>
        <div style='color:#4a6080;font-size:0.85rem;margin-top:12px;'>
            The model will download live data, engineer features,<br>
            train an LSTM, and generate an investment signal.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Step 1: Download data ────────────────────────────────────
with st.spinner("📡 Downloading market data…"):
    raw_df = download_data(ticker, period_days)

if raw_df.empty or len(raw_df) < 100:
    st.error(f"Not enough data for {ticker}. Try a longer period.")
    st.stop()

st.success(f"✅  Downloaded **{len(raw_df):,}** trading days of data for **{ticker}**")

# ── Candlestick chart ────────────────────────────────────────
st.markdown("### 🕯 Price Chart with Moving Averages")
sma20_plot = raw_df["Close"].rolling(20).mean()
sma50_plot = raw_df["Close"].rolling(50).mean()

fig_candle = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    row_heights=[0.75, 0.25], vertical_spacing=0.04,
    subplot_titles=("Price & Moving Averages", "Volume")
)
fig_candle.add_trace(go.Candlestick(
    x=raw_df.index, open=raw_df["Open"], high=raw_df["High"],
    low=raw_df["Low"], close=raw_df["Close"],
    increasing_line_color="#00e676", decreasing_line_color="#ef5350",
    name="OHLC"
), row=1, col=1)
fig_candle.add_trace(go.Scatter(
    x=raw_df.index, y=sma20_plot, line=dict(color="#00e5ff", width=1.5),
    name="SMA 20"
), row=1, col=1)
fig_candle.add_trace(go.Scatter(
    x=raw_df.index, y=sma50_plot, line=dict(color="#ff9800", width=1.5),
    name="SMA 50"
), row=1, col=1)
colors_vol = ["#00e676" if raw_df["Close"].iloc[i] >= raw_df["Open"].iloc[i]
              else "#ef5350" for i in range(len(raw_df))]
fig_candle.add_trace(go.Bar(
    x=raw_df.index, y=raw_df["Volume"], marker_color=colors_vol,
    name="Volume", opacity=0.7
), row=2, col=1)
fig_candle.update_layout(
    **PLOTLY_THEME, height=550,
    xaxis_rangeslider_visible=False,
    showlegend=True,
    legend=dict(bgcolor="#111827", bordercolor="#1e2d45"),
    margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(fig_candle, use_container_width=True)

# ── Step 2: Feature Engineering ──────────────────────────────
with st.spinner("🔬 Engineering features…"):
    feat_df = engineer_features(raw_df)
    labels  = make_labels(raw_df.loc[feat_df.index], forecast_horizon, buy_threshold)

# Align
common_idx = feat_df.index.intersection(labels.index)
feat_df    = feat_df.loc[common_idx]
labels     = labels.loc[common_idx]
# Drop last `forecast_horizon` rows (no valid label)
feat_df = feat_df.iloc[:-forecast_horizon]
labels  = labels.iloc[:-forecast_horizon]

n_features = feat_df.shape[1]
st.markdown(f"**{n_features} features engineered** across **{len(feat_df):,}** trading days")

with st.expander("📋 Feature Table (first 100 rows)", expanded=False):
    st.dataframe(feat_df.head(100).style.format("{:.4f}"), use_container_width=True)

# ── Step 3: Data Preparation ─────────────────────────────────
n = len(feat_df)
train_end = int(n * 0.80)
val_end   = int(n * 0.90)

X_all = feat_df.values
y_all = labels.values.astype(np.float32)

# Scale — fit on train only
scaler = MinMaxScaler()
X_train_raw = X_all[:train_end]
X_val_raw   = X_all[train_end:val_end]
X_test_raw  = X_all[val_end:]

scaler.fit(X_train_raw)
X_train_s = scaler.transform(X_train_raw)
X_val_s   = scaler.transform(X_val_raw)
X_test_s  = scaler.transform(X_test_raw)

y_train_r = y_all[:train_end]
y_val_r   = y_all[train_end:val_end]
y_test_r  = y_all[val_end:]

# Sliding windows
X_train, y_train = build_sequences(X_train_s, y_train_r, window_size)
X_val,   y_val   = build_sequences(X_val_s,   y_val_r,   window_size)
X_test,  y_test  = build_sequences(X_test_s,  y_test_r,  window_size)

# Data split metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Train Samples",      f"{len(X_train):,}")
col2.metric("Validation Samples", f"{len(X_val):,}")
col3.metric("Test Samples",       f"{len(X_test):,}")
buy_pct = y_all.mean() * 100
col4.metric("BUY Label Rate",     f"{buy_pct:.1f}%")

if len(X_train) < 30 or len(X_test) < 10:
    st.error("Not enough samples for training. Try a longer period or smaller window.")
    st.stop()

# ── Step 4 & 5: Build + Train ────────────────────────────────
st.markdown("### 🧠 Training LSTM Model")

with st.expander("Model Architecture", expanded=False):
    arch_rows = [
        {"Layer": "Input",    "Output Shape": f"(None, {window_size}, {n_features})", "Parameters": "—"},
        {"Layer": f"LSTM-1 ({lstm1_units} units)",  "Output Shape": f"(None, {window_size}, {lstm1_units})", "Parameters": f"{4*(n_features*lstm1_units + lstm1_units*lstm1_units + lstm1_units):,}"},
        {"Layer": f"Dropout ({dropout_rate})",       "Output Shape": "—", "Parameters": "0"},
        {"Layer": f"LSTM-2 ({lstm2_units} units)",   "Output Shape": f"(None, {lstm2_units})", "Parameters": f"{4*(lstm1_units*lstm2_units + lstm2_units*lstm2_units + lstm2_units):,}"},
        {"Layer": f"Dropout ({dropout_rate})",       "Output Shape": "—", "Parameters": "0"},
        {"Layer": "Dense-32 (ReLU)", "Output Shape": "(None, 32)", "Parameters": f"{lstm2_units*32+32:,}"},
        {"Layer": f"Dropout ({dropout_rate/2:.2f})", "Output Shape": "—", "Parameters": "0"},
        {"Layer": "Dense-1 (Sigmoid)", "Output Shape": "(None, 1)", "Parameters": "33"},
    ]
    st.table(pd.DataFrame(arch_rows))

model = build_model(n_features, window_size, lstm1_units, lstm2_units, dropout_rate)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=0),
]

progress_bar  = st.progress(0)
status_text   = st.empty()
history_store = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

# Custom callback for live progress
class StreamlitCallback(tf.keras.callbacks.Callback):
    def __init__(self, max_epochs):
        self.max_epochs = max_epochs
        self.epoch_num  = 0

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_num += 1
        history_store["train_loss"].append(logs.get("loss", 0))
        history_store["val_loss"].append(logs.get("val_loss", 0))
        history_store["train_acc"].append(logs.get("accuracy", 0))
        history_store["val_acc"].append(logs.get("val_accuracy", 0))
        pct = min(int(self.epoch_num / self.max_epochs * 100), 100)
        progress_bar.progress(pct)
        status_text.markdown(
            f"Epoch **{self.epoch_num}** — "
            f"Loss: `{logs.get('loss',0):.4f}` | "
            f"Val Loss: `{logs.get('val_loss',0):.4f}` | "
            f"Acc: `{logs.get('accuracy',0)*100:.1f}%`"
        )

MAX_EPOCHS = 100
st_cb = StreamlitCallback(MAX_EPOCHS)
callbacks.append(st_cb)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=MAX_EPOCHS,
    batch_size=32,
    callbacks=callbacks,
    verbose=0,
)

progress_bar.progress(100)
status_text.success(f"✅ Training complete — {len(history.history['loss'])} epochs")

# ── Training loss curve ───────────────────────────────────────
st.markdown("### 📉 Training Loss Curve")
epochs_ran = list(range(1, len(history_store["train_loss"]) + 1))
fig_loss = go.Figure()
fig_loss.add_trace(go.Scatter(
    x=epochs_ran, y=history_store["train_loss"],
    mode="lines", name="Train Loss",
    line=dict(color="#00e5ff", width=2)
))
fig_loss.add_trace(go.Scatter(
    x=epochs_ran, y=history_store["val_loss"],
    mode="lines", name="Val Loss",
    line=dict(color="#ff9800", width=2, dash="dash")
))
fig_loss.update_layout(
    **PLOTLY_THEME, height=320,
    xaxis_title="Epoch", yaxis_title="Binary Cross-Entropy Loss",
    legend=dict(bgcolor="#111827", bordercolor="#1e2d45"),
    margin=dict(l=10, r=10, t=20, b=10),
)
st.plotly_chart(fig_loss, use_container_width=True)

# ── Step 6: Evaluation ───────────────────────────────────────
st.markdown("### 📊 Model Evaluation (Test Set)")
y_prob_test = model.predict(X_test, verbose=0).flatten()
y_pred_test = (y_prob_test >= 0.5).astype(int)

acc     = accuracy_score(y_test, y_pred_test)
try:
    auc = roc_auc_score(y_test, y_prob_test)
except Exception:
    auc = float("nan")
report  = classification_report(y_test, y_pred_test,
                                 target_names=["SELL/HOLD", "BUY"],
                                 output_dict=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy",    f"{acc*100:.1f}%")
m2.metric("ROC-AUC",     f"{auc:.3f}" if not np.isnan(auc) else "N/A")
m3.metric("BUY Precision", f"{report.get('BUY',{}).get('precision',0)*100:.1f}%")
m4.metric("BUY Recall",    f"{report.get('BUY',{}).get('recall',0)*100:.1f}%")

with st.expander("Full Classification Report", expanded=False):
    report_df = pd.DataFrame(report).T.drop(columns=["support"], errors="ignore")
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

# ── BUY Probability chart over test period ──────────────────
test_dates = feat_df.index[val_end + window_size: val_end + window_size + len(y_prob_test)]
if len(test_dates) == len(y_prob_test):
    st.markdown("### 🔮 BUY Probability — Test Period")
    fig_prob = go.Figure()
    fig_prob.add_hrect(y0=0.65, y1=1.0, fillcolor="#00c853", opacity=0.08, line_width=0)
    fig_prob.add_hrect(y0=0.52, y1=0.65, fillcolor="#43a047", opacity=0.06, line_width=0)
    fig_prob.add_hrect(y0=0.35, y1=0.52, fillcolor="#f57f17", opacity=0.06, line_width=0)
    fig_prob.add_hrect(y0=0.0,  y1=0.35, fillcolor="#c62828", opacity=0.06, line_width=0)
    fig_prob.add_hline(y=0.5, line_dash="dash", line_color="#4a6080", line_width=1)
    fig_prob.add_trace(go.Scatter(
        x=test_dates, y=y_prob_test,
        mode="lines", name="BUY Probability",
        line=dict(color="#00e5ff", width=1.5),
        fill="tozeroy", fillcolor="rgba(0,229,255,0.06)"
    ))
    fig_prob.update_layout(
        **PLOTLY_THEME, height=300,
        yaxis=dict(**PLOTLY_THEME["yaxis"], range=[0, 1],
                   tickvals=[0, 0.2, 0.35, 0.52, 0.65, 1.0]),
        xaxis_title="Date", yaxis_title="P(BUY)",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    # Signals overlaid on price chart (test period)
    st.markdown("### 🏁 Signals Overlaid on Price (Test Period)")
    price_test = raw_df["Close"].loc[test_dates] if all(d in raw_df.index for d in test_dates) else None
    if price_test is not None and len(price_test) > 0:
        buy_mask  = y_prob_test >= 0.52
        sell_mask = y_prob_test < 0.35

        fig_sig = go.Figure()
        fig_sig.add_trace(go.Scatter(
            x=test_dates, y=price_test.values,
            mode="lines", name="Close Price",
            line=dict(color="#c8d8e8", width=1.5)
        ))
        if buy_mask.any():
            fig_sig.add_trace(go.Scatter(
                x=test_dates[buy_mask], y=price_test.values[buy_mask],
                mode="markers", name="BUY Signal",
                marker=dict(color="#00e676", size=8, symbol="triangle-up")
            ))
        if sell_mask.any():
            fig_sig.add_trace(go.Scatter(
                x=test_dates[sell_mask], y=price_test.values[sell_mask],
                mode="markers", name="SELL Signal",
                marker=dict(color="#ef5350", size=8, symbol="triangle-down")
            ))
        fig_sig.update_layout(
            **PLOTLY_THEME, height=320,
            legend=dict(bgcolor="#111827", bordercolor="#1e2d45"),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_sig, use_container_width=True)

# ── Final Signal (most recent window) ────────────────────────
st.markdown("---")
st.markdown("## 🎯 Investment Signal")

X_full_scaled = scaler.transform(X_all)
latest_window = X_full_scaled[-window_size:][np.newaxis, :, :]
latest_prob   = float(model.predict(latest_window, verbose=0)[0][0])
signal_label, signal_cls, signal_icon = get_signal(latest_prob)

st.markdown(f"""
<div class="signal-box {signal_cls}">
    <div class="signal-label">{signal_icon} {signal_label}</div>
    <div class="signal-prob">BUY Probability: {latest_prob*100:.1f}%  •  Ticker: {ticker}  •  Horizon: {forecast_horizon} days</div>
</div>
""", unsafe_allow_html=True)

explanation = explain_signal(signal_label, latest_prob, ticker, forecast_horizon, buy_threshold)
st.markdown(explanation)

st.warning(
    "⚠️ **Educational Use Only** — This output is generated by a machine learning model "
    "trained on historical price data. It does not constitute financial advice. "
    "Markets involve risk and past performance is not indicative of future results. "
    "Please consult a licensed financial professional before making any investment decisions."
)

# ── Tuning Guide ─────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🛠 Hyperparameter Tuning Guide")
tuning_data = {
    "Parameter":     ["Lookback Window", "Forecast Horizon", "BUY Threshold",
                      "LSTM Units (L1)", "LSTM Units (L2)", "Dropout Rate", "Data Period"],
    "Current Value": [window_size, forecast_horizon, f"{buy_threshold}%",
                      lstm1_units, lstm2_units, dropout_rate, period_label],
    "Effect (↑ increase)": [
        "More context, slower training, may capture longer trends",
        "Easier to predict (noisier signal vs. trend)",
        "Fewer BUY labels, harder classification",
        "More capacity, risk of overfitting on small datasets",
        "More capacity in 2nd layer, marginal gain",
        "Less overfitting, may underfit small datasets",
        "More training data, slower download",
    ],
    "Recommended Range": [
        "15 – 40 days", "3 – 10 days", "1 – 3%",
        "64 – 256", "32 – 128", "0.2 – 0.4", "2 – 5 years",
    ],
}
st.dataframe(pd.DataFrame(tuning_data), use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#4a6080;font-size:0.75rem;font-family:Space Mono,monospace;'>"
    "LSTM Stock Analyzer — Educational Project — Not Financial Advice"
    "</div>",
    unsafe_allow_html=True,
)
