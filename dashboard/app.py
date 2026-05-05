"""
dashboard/app.py
================
Interactive Streamlit dashboard for the alpha-pipeline project.

Features
--------
* Ticker dropdown populated live from the DuckDB database.
* Price-history chart with SMA lines and buy / sell signal markers
  rendered as green ▲ / red ▼ Plotly scatter overlays.
* Date-range slider to adjust the backtest window interactively.
* Signal comparison table — Momentum (ROC), RSI, SMA Crossover, and
  Volatility Regime signals — each with its own Sharpe ratio, max
  drawdown, total return, and number of trades.
* Cumulative-returns chart comparing every signal strategy against
  a buy-and-hold benchmark.

Run
---
::

    streamlit run dashboard/app.py

Requirements
------------
streamlit>=1.32.0, plotly>=5.18.0, duckdb, pandas, numpy
(all in requirements.txt)
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ── Make sure the project root is on sys.path so alpha_pipeline imports work
#    whether the user runs `streamlit run dashboard/app.py` from the project
#    root OR from inside the dashboard/ folder.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from alpha_pipeline.ingestion import Ingester        # noqa: E402
from alpha_pipeline.features  import compute_features  # noqa: E402
from alpha_pipeline.backtest  import Backtester        # noqa: E402

# ── Constants ──────────────────────────────────────────────────────────────────

_DB_PATH      = _PROJECT_ROOT / "data" / "prices.duckdb"
_ANNUALISE    = 252.0

# Colour palette (Plotly-compatible strings)
_COLOURS = {
    "price":       "#4C8BF5",
    "sma_fast":    "#F5A623",
    "sma_slow":    "#9B59B6",
    "buy":         "#27AE60",
    "sell":        "#E74C3C",
    "hold":        "#95A5A6",
    "momentum":    "#E67E22",
    "rsi":         "#1ABC9C",
    "sma":         "#3498DB",
    "vol":         "#9B59B6",
}

# Signal display metadata
_SIGNAL_META: Dict[str, Dict] = {
    "SMA Crossover":   {"col": "signal_sma",  "colour": _COLOURS["sma"]},
    "Momentum (ROC>0)":{"col": "signal_mom",  "colour": _COLOURS["momentum"]},
    "RSI (>50)":       {"col": "signal_rsi",  "colour": _COLOURS["rsi"]},
    "Low Volatility":  {"col": "signal_vol",  "colour": _COLOURS["vol"]},
}

# ── Page configuration ─────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "Alpha Pipeline Dashboard",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Shared CSS tweak ───────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-label  { font-size: 0.82rem; color: #888; }
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Helpers ────────────────────────────────────────────────────────────────────


@st.cache_data(show_spinner=False)
def _available_tickers(db_path: str) -> List[str]:
    """Return tickers stored in DuckDB (cached)."""
    try:
        with Ingester(db_path=db_path) as ing:
            return ing.available_tickers()
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def _load_ohlcv(db_path: str, ticker: str) -> pd.DataFrame:
    """Load full OHLCV history for *ticker* from DuckDB (cached per ticker)."""
    with Ingester(db_path=db_path) as ing:
        df = ing.load(ticker)
    return df


def _compute_signals(
    df: pd.DataFrame,
    sma_fast: int,
    sma_slow: int,
) -> pd.DataFrame:
    """Compute features and derive four independent trading signals.

    Parameters
    ----------
    df       : OHLCV DataFrame indexed by date.
    sma_fast : Fast SMA window in trading days.
    sma_slow : Slow SMA window in trading days.

    Returns
    -------
    pd.DataFrame
        Feature-enriched DataFrame with four ``signal_*`` columns:

        * ``signal_sma``  – SMA crossover (fast > slow → 1).
        * ``signal_mom``  – Momentum: 1 when 20-day ROC > 0.
        * ``signal_rsi``  – RSI: 1 when RSI > 50 (bullish regime).
        * ``signal_vol``  – Volatility regime: 1 when current vol is
                           below its own 20-day rolling mean (low-vol
                           = trending regime, historically favourable).
    """
    feat = compute_features(df, sma_fast=sma_fast, sma_slow=sma_slow)

    # 1. SMA Crossover — already in feat["sma_signal"]
    feat["signal_sma"] = feat["sma_signal"]

    # 2. Momentum: positive rate-of-change → long
    feat["signal_mom"] = (feat["momentum"] > 0).astype(int)

    # 3. RSI > 50: price is trending up on a 14-day basis → long
    feat["signal_rsi"] = (feat["rsi"] > 50).astype(int)

    # 4. Low-volatility regime: vol below its 20-day rolling mean
    vol_mean            = feat["volatility"].rolling(20).mean()
    feat["signal_vol"]  = (feat["volatility"] < vol_mean).astype(int)

    return feat


def _run_signal_backtest(
    feat:       pd.DataFrame,
    signal_col: str,
    price_col:  str = "adj_close",
    fees:       float = 0.001,
    slippage:   float = 0.0005,
) -> Dict:
    """Run a single-signal backtest and return a metrics dict.

    Parameters
    ----------
    feat       : Feature DataFrame with the signal column.
    signal_col : Column name of the 0/1 signal to backtest.
    price_col  : Price series column.
    fees       : Round-trip commission (decimal).
    slippage   : One-way slippage (decimal).

    Returns
    -------
    dict with keys: sharpe, max_drawdown, total_return,
    annualised_return, num_trades, win_rate, cum_returns.
    """
    clean = feat[[price_col, signal_col]].dropna()
    if clean.empty or clean[signal_col].sum() == 0:
        empty = pd.Series(1.0, index=feat.index)
        return dict(sharpe=0.0, max_drawdown=0.0, total_return=0.0,
                    annualised_return=0.0, num_trades=0, win_rate=0.0,
                    cum_returns=empty)

    prices   = clean[price_col].astype(float)
    signal   = clean[signal_col].astype(int)
    ret      = prices.pct_change().fillna(0.0)
    position = signal.shift(1, fill_value=0).astype(float)
    cost     = position.diff().abs().fillna(0.0) * (fees + slippage)
    strat    = position * ret - cost

    # Cumulative returns (aligned to full feat index)
    cum = (1 + strat).cumprod()
    cum = cum.reindex(feat.index).ffill().fillna(1.0)

    total_ret  = float((1 + strat).prod() - 1)
    n_years    = len(prices) / _ANNUALISE
    ann_ret    = (1 + total_ret) ** (1 / max(n_years, 1e-9)) - 1
    excess     = strat
    sharpe     = (
        float(excess.mean() / excess.std() * np.sqrt(_ANNUALISE))
        if excess.std() > 0 else 0.0
    )
    rolling_max = cum.cummax()
    max_dd      = float(-((cum - rolling_max) / rolling_max).min())

    entries    = (position == 1) & (position.shift(1, fill_value=0) == 0)
    exits      = (position == 0) & (position.shift(1, fill_value=1) == 1)
    n_trades   = int(entries.sum())
    wins       = 0
    if n_trades > 0:
        for ei in entries[entries].index:
            fut = exits[exits].index
            fut = fut[fut > ei]
            xi  = fut[0] if len(fut) else prices.index[-1]
            if prices[xi] > prices[ei]:
                wins += 1

    return dict(
        sharpe            = sharpe,
        max_drawdown      = max_dd,
        total_return      = total_ret,
        annualised_return = ann_ret,
        num_trades        = n_trades,
        win_rate          = wins / max(n_trades, 1),
        cum_returns       = cum,
    )


def _entry_exit_dates(
    signal: pd.Series,
) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return (entry_dates, exit_dates) from a 0/1 signal series."""
    prev    = signal.shift(1, fill_value=0).astype(int)
    entries = signal.index[(signal == 1) & (prev == 0)]
    exits   = signal.index[(signal == 0) & (prev == 1)]
    return pd.DatetimeIndex(entries), pd.DatetimeIndex(exits)


def _colour_metric(value: float, positive_good: bool = True) -> str:
    """Return a Rich-style colour tag for a numeric metric value."""
    if positive_good:
        return "normal" if value >= 0 else "inverse"
    return "inverse" if value >= 0 else "normal"


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.markdown("---")

    # ── Database check ────────────────────────────────────────────────────────
    if not _DB_PATH.exists():
        st.error(
            f"Database not found at `{_DB_PATH}`.\n\n"
            "Run `python main.py ingest` first to download data."
        )
        st.stop()

    tickers = _available_tickers(str(_DB_PATH))
    if not tickers:
        st.error("No tickers found in the database. Run `python main.py ingest` first.")
        st.stop()

    # ── Ticker selector ───────────────────────────────────────────────────────
    st.markdown("#### 📌 Ticker")
    ticker = st.selectbox(
        "Select ticker",
        options   = tickers,
        index     = 0,
        label_visibility = "collapsed",
    )

    # ── Load full OHLCV for selected ticker ───────────────────────────────────
    with st.spinner(f"Loading {ticker} …"):
        raw_df = _load_ohlcv(str(_DB_PATH), ticker)

    if raw_df.empty:
        st.error(f"No data for {ticker}.")
        st.stop()

    raw_df.index = pd.to_datetime(raw_df.index)
    full_min = raw_df.index.min().date()
    full_max = raw_df.index.max().date()

    # ── Date range slider ─────────────────────────────────────────────────────
    st.markdown("#### 📅 Date Range")
    default_start = max(full_min, (raw_df.index.max() - pd.DateOffset(years=4)).date())
    date_range = st.slider(
        "Backtest window",
        min_value        = full_min,
        max_value        = full_max,
        value            = (default_start, full_max),
        format           = "YYYY-MM-DD",
        label_visibility = "collapsed",
    )
    start_date, end_date = date_range

    # ── SMA parameters ────────────────────────────────────────────────────────
    st.markdown("#### 📐 SMA Windows")
    col_a, col_b = st.columns(2)
    with col_a:
        sma_fast = st.number_input("Fast", min_value=5,  max_value=100, value=20, step=5)
    with col_b:
        sma_slow = st.number_input("Slow", min_value=10, max_value=300, value=50, step=10)

    if sma_fast >= sma_slow:
        st.warning("Fast SMA must be shorter than slow SMA.")
        st.stop()

    # ── Signal for price chart ─────────────────────────────────────────────────
    st.markdown("#### 🔍 Signal on Price Chart")
    chart_signal_name = st.selectbox(
        "Signal overlay",
        options          = list(_SIGNAL_META.keys()),
        index            = 0,
        label_visibility = "collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<small>Data: DuckDB · Charts: Plotly · "
        "[alpha-pipeline](https://github.com)</small>",
        unsafe_allow_html=True,
    )

# ── Slice DataFrame to selected date range ─────────────────────────────────────

df = raw_df.loc[str(start_date): str(end_date)].copy()

if len(df) < 60:
    st.warning("Select a wider date range — fewer than 60 rows available for this window.")
    st.stop()

# ── Compute features and all signals ──────────────────────────────────────────

with st.spinner("Computing signals …"):
    feat = _compute_signals(df, sma_fast=int(sma_fast), sma_slow=int(sma_slow))

# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown(f"# 📈 {ticker} — Alpha Pipeline Dashboard")
st.markdown(
    f"`{start_date}` → `{end_date}`  ·  "
    f"**{len(df):,}** trading days  ·  "
    f"SMA({int(sma_fast)}/{int(sma_slow)})"
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Price History + Buy / Sell Signal Markers
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("## 1 · Price History & Signals")

chart_col = _SIGNAL_META[chart_signal_name]["col"]
feat_clean = feat.dropna(subset=["adj_close", chart_col])
signal_series = feat_clean[chart_col].astype(int)

entry_dates, exit_dates = _entry_exit_dates(signal_series)

# Restrict markers to rows where we have valid price data
entry_prices = feat_clean.loc[feat_clean.index.isin(entry_dates), "adj_close"]
exit_prices  = feat_clean.loc[feat_clean.index.isin(exit_dates),  "adj_close"]

fig_price = make_subplots(
    rows=2, cols=1,
    row_heights=[0.75, 0.25],
    shared_xaxes=True,
    vertical_spacing=0.03,
    subplot_titles=(f"{ticker} Adjusted Close", "Volume"),
)

# ── Price line ────────────────────────────────────────────────────────────────
fig_price.add_trace(
    go.Scatter(
        x    = feat_clean.index,
        y    = feat_clean["adj_close"],
        mode = "lines",
        name = "Adj Close",
        line = dict(color=_COLOURS["price"], width=1.8),
    ),
    row=1, col=1,
)

# ── SMA lines ─────────────────────────────────────────────────────────────────
if "sma_fast_val" in feat_clean.columns:
    fig_price.add_trace(
        go.Scatter(
            x    = feat_clean.index,
            y    = feat_clean["sma_fast_val"],
            mode = "lines",
            name = f"SMA {int(sma_fast)}",
            line = dict(color=_COLOURS["sma_fast"], width=1.2, dash="dot"),
            opacity = 0.85,
        ),
        row=1, col=1,
    )
    fig_price.add_trace(
        go.Scatter(
            x    = feat_clean.index,
            y    = feat_clean["sma_slow_val"],
            mode = "lines",
            name = f"SMA {int(sma_slow)}",
            line = dict(color=_COLOURS["sma_slow"], width=1.2, dash="dot"),
            opacity = 0.85,
        ),
        row=1, col=1,
    )

# ── Buy markers (▲) ──────────────────────────────────────────────────────────
if not entry_prices.empty:
    fig_price.add_trace(
        go.Scatter(
            x      = entry_prices.index,
            y      = entry_prices.values * 0.985,   # slightly below price
            mode   = "markers",
            name   = "Buy signal",
            marker = dict(
                symbol = "triangle-up",
                size   = 10,
                color  = _COLOURS["buy"],
                line   = dict(color="white", width=0.8),
            ),
        ),
        row=1, col=1,
    )

# ── Sell markers (▼) ─────────────────────────────────────────────────────────
if not exit_prices.empty:
    fig_price.add_trace(
        go.Scatter(
            x      = exit_prices.index,
            y      = exit_prices.values * 1.015,    # slightly above price
            mode   = "markers",
            name   = "Sell signal",
            marker = dict(
                symbol = "triangle-down",
                size   = 10,
                color  = _COLOURS["sell"],
                line   = dict(color="white", width=0.8),
            ),
        ),
        row=1, col=1,
    )

# ── Volume bars ───────────────────────────────────────────────────────────────
if "volume" in feat_clean.columns:
    fig_price.add_trace(
        go.Bar(
            x       = feat_clean.index,
            y       = feat_clean["volume"],
            name    = "Volume",
            marker_color = _COLOURS["price"],
            opacity = 0.4,
        ),
        row=2, col=1,
    )

fig_price.update_layout(
    height          = 560,
    hovermode       = "x unified",
    legend          = dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    margin          = dict(l=0, r=0, t=30, b=0),
    plot_bgcolor    = "#0e1117",
    paper_bgcolor   = "#0e1117",
    font_color      = "#fafafa",
    xaxis_rangeslider_visible = False,
)
fig_price.update_xaxes(showgrid=True, gridcolor="#1e2130", zeroline=False)
fig_price.update_yaxes(showgrid=True, gridcolor="#1e2130", zeroline=False)

st.plotly_chart(fig_price, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Signal Comparison Table
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("## 2 · Signal Comparison")
st.markdown(
    "Each signal is backtested independently on the same ticker and date range "
    "with identical fee/slippage assumptions (10 bps commission, 5 bps slippage)."
)

# Run all four backtests
with st.spinner("Running signal backtests …"):
    bt_results: Dict[str, Dict] = {}
    for sig_name, meta in _SIGNAL_META.items():
        bt_results[sig_name] = _run_signal_backtest(
            feat, signal_col=meta["col"]
        )

# Build comparison DataFrame
rows = []
for sig_name, res in bt_results.items():
    rows.append({
        "Signal":            sig_name,
        "Sharpe Ratio":      res["sharpe"],
        "Max Drawdown":      res["max_drawdown"],
        "Ann. Return":       res["annualised_return"],
        "Total Return":      res["total_return"],
        "# Trades":          res["num_trades"],
        "Win Rate":          res["win_rate"],
    })

# Buy-and-hold row
bh_ret      = df["adj_close"].pct_change().fillna(0.0)
bh_total    = float((1 + bh_ret).prod() - 1)
bh_nyears   = len(df) / _ANNUALISE
bh_ann      = (1 + bh_total) ** (1 / max(bh_nyears, 1e-9)) - 1
bh_sharpe   = float(bh_ret.mean() / bh_ret.std() * np.sqrt(_ANNUALISE)) if bh_ret.std() > 0 else 0.0
bh_cum      = (1 + bh_ret).cumprod()
bh_max_dd   = float(-((bh_cum - bh_cum.cummax()) / bh_cum.cummax()).min())
rows.append({
    "Signal":        "Buy & Hold ◀ benchmark",
    "Sharpe Ratio":  bh_sharpe,
    "Max Drawdown":  bh_max_dd,
    "Ann. Return":   bh_ann,
    "Total Return":  bh_total,
    "# Trades":      1,
    "Win Rate":      1.0 if bh_total > 0 else 0.0,
})

cmp_df = pd.DataFrame(rows).set_index("Signal")

# ── Plotly table (rich formatting) ────────────────────────────────────────────
def _fmt_pct(v: float) -> str: return f"{v:+.1%}"
def _fmt_num(v: float) -> str: return f"{v:+.3f}"
def _fmt_dd(v: float)  -> str: return f"{v:.1%}"

header_vals = ["Signal", "Sharpe", "Max DD", "Ann. Return",
               "Total Return", "# Trades", "Win Rate"]

cell_vals = [
    list(cmp_df.index),
    [_fmt_num(v) for v in cmp_df["Sharpe Ratio"]],
    [_fmt_dd(v)  for v in cmp_df["Max Drawdown"]],
    [_fmt_pct(v) for v in cmp_df["Ann. Return"]],
    [_fmt_pct(v) for v in cmp_df["Total Return"]],
    [str(v)      for v in cmp_df["# Trades"]],
    [f"{v:.0%}"  for v in cmp_df["Win Rate"]],
]

# Colour-code Sharpe and return cells
def _cell_colours(values: pd.Series, good_high: bool = True) -> List[str]:
    colours = []
    for v in values:
        if good_high:
            colours.append("#1a3d2b" if v >= 0 else "#3d1a1a")
        else:
            colours.append("#3d1a1a" if v >= 0 else "#1a3d2b")
    return colours

fill_colours = [
    ["#1a1f2e"] * len(cmp_df),                               # Signal col
    _cell_colours(cmp_df["Sharpe Ratio"]),                    # Sharpe
    _cell_colours(cmp_df["Max Drawdown"], good_high=False),   # Max DD (lower = better)
    _cell_colours(cmp_df["Ann. Return"]),
    _cell_colours(cmp_df["Total Return"]),
    ["#1a1f2e"] * len(cmp_df),
    ["#1a1f2e"] * len(cmp_df),
]

fig_table = go.Figure(data=[go.Table(
    columnwidth = [220, 100, 100, 120, 130, 90, 100],
    header = dict(
        values    = [f"<b>{h}</b>" for h in header_vals],
        fill_color= "#1e2130",
        font      = dict(color="white", size=13),
        align     = "center",
        height    = 36,
    ),
    cells = dict(
        values     = cell_vals,
        fill_color = fill_colours,
        font       = dict(color="white", size=12),
        align      = ["left"] + ["center"] * 6,
        height     = 32,
    ),
)])
fig_table.update_layout(
    margin        = dict(l=0, r=0, t=0, b=0),
    paper_bgcolor = "#0e1117",
    height        = 40 + 36 + 32 * len(cmp_df),
)
st.plotly_chart(fig_table, use_container_width=True)

# ── Quick metric cards for the selected chart signal ──────────────────────────
sel = bt_results[chart_signal_name]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Sharpe Ratio",     f"{sel['sharpe']:+.3f}")
m2.metric("Max Drawdown",     f"{sel['max_drawdown']:.1%}")
m3.metric("Ann. Return",      f"{sel['annualised_return']:+.1%}")
m4.metric("Win Rate",         f"{sel['win_rate']:.0%}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Cumulative Returns vs Buy-and-Hold
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown("## 3 · Cumulative Returns vs Buy & Hold")

fig_cum = go.Figure()

# Buy-and-hold benchmark
bh_cum_full = (1 + bh_ret).cumprod().reindex(feat.index).ffill().fillna(1.0)

fig_cum.add_trace(go.Scatter(
    x    = bh_cum_full.index,
    y    = bh_cum_full.values,
    mode = "lines",
    name = "Buy & Hold",
    line = dict(color=_COLOURS["hold"], width=1.8, dash="dash"),
))

# One line per signal strategy
for sig_name, meta in _SIGNAL_META.items():
    cum_s = bt_results[sig_name]["cum_returns"]
    fig_cum.add_trace(go.Scatter(
        x    = cum_s.index,
        y    = cum_s.values,
        mode = "lines",
        name = sig_name,
        line = dict(color=meta["colour"], width=2.0),
    ))

# Shade the area between best strategy and buy-and-hold
best_name  = max(bt_results, key=lambda k: bt_results[k]["total_return"])
best_cum   = bt_results[best_name]["cum_returns"]
best_colour= _SIGNAL_META[best_name]["colour"]

fig_cum.add_trace(go.Scatter(
    x          = bh_cum_full.index.tolist() + best_cum.index[::-1].tolist(),
    y          = bh_cum_full.values.tolist() + best_cum.values[::-1].tolist(),
    fill       = "toself",
    fillcolor  = best_colour,
    opacity    = 0.07,
    line       = dict(width=0),
    showlegend = False,
    hoverinfo  = "skip",
))

# Reference line at 1.0
fig_cum.add_hline(
    y           = 1.0,
    line_dash   = "dot",
    line_color  = "#555",
    annotation_text = "Starting capital",
    annotation_position = "bottom right",
)

fig_cum.update_layout(
    height       = 420,
    hovermode    = "x unified",
    legend       = dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    margin       = dict(l=0, r=0, t=10, b=0),
    plot_bgcolor = "#0e1117",
    paper_bgcolor= "#0e1117",
    font_color   = "#fafafa",
    yaxis_title  = "Portfolio value (starting = 1.0)",
    xaxis_title  = "",
)
fig_cum.update_xaxes(showgrid=True, gridcolor="#1e2130")
fig_cum.update_yaxes(showgrid=True, gridcolor="#1e2130", zeroline=False)

st.plotly_chart(fig_cum, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Individual Signal Deep-Dive
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown("## 4 · Signal Deep-Dive")
st.markdown(
    "Select a signal below to inspect its indicator values alongside "
    "entry/exit markers."
)

deep_signal = st.selectbox(
    "Choose signal to inspect",
    options = list(_SIGNAL_META.keys()),
    index   = list(_SIGNAL_META.keys()).index(chart_signal_name),
    key     = "deep_signal_select",
)
deep_col = _SIGNAL_META[deep_signal]["col"]
deep_colour = _SIGNAL_META[deep_signal]["colour"]

# Determine which indicator to plot in the lower panel
_INDICATOR_MAP = {
    "SMA Crossover":    ("sma_fast_val", "sma_slow_val"),
    "Momentum (ROC>0)": ("momentum",     None),
    "RSI (>50)":        ("rsi",          None),
    "Low Volatility":   ("volatility",   None),
}
ind_primary, ind_secondary = _INDICATOR_MAP[deep_signal]

feat_dd = feat.dropna(subset=["adj_close", deep_col])
sig_dd  = feat_dd[deep_col].astype(int)

dd_entries, dd_exits = _entry_exit_dates(sig_dd)
dd_entry_px = feat_dd.loc[feat_dd.index.isin(dd_entries), "adj_close"]
dd_exit_px  = feat_dd.loc[feat_dd.index.isin(dd_exits),  "adj_close"]

fig_deep = make_subplots(
    rows=2, cols=1,
    row_heights=[0.6, 0.4],
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=(
        f"{ticker} — {deep_signal} signals",
        f"Indicator: {ind_primary}" + (f" & {ind_secondary}" if ind_secondary else ""),
    ),
)

# Price
fig_deep.add_trace(
    go.Scatter(x=feat_dd.index, y=feat_dd["adj_close"],
               mode="lines", name="Adj Close",
               line=dict(color=_COLOURS["price"], width=1.8)),
    row=1, col=1,
)

# Shaded long periods
in_trade = False
for i, (dt, s) in enumerate(sig_dd.items()):
    if s == 1 and not in_trade:
        trade_start = dt
        in_trade = True
    elif s == 0 and in_trade:
        fig_deep.add_vrect(
            x0=trade_start, x1=dt,
            fillcolor=deep_colour, opacity=0.12,
            line_width=0, row=1, col=1,
        )
        in_trade = False
if in_trade:
    fig_deep.add_vrect(
        x0=trade_start, x1=sig_dd.index[-1],
        fillcolor=deep_colour, opacity=0.12,
        line_width=0, row=1, col=1,
    )

# Buy / sell markers
if not dd_entry_px.empty:
    fig_deep.add_trace(
        go.Scatter(x=dd_entry_px.index, y=dd_entry_px.values * 0.985,
                   mode="markers", name="Buy",
                   marker=dict(symbol="triangle-up", size=9,
                               color=_COLOURS["buy"],
                               line=dict(color="white", width=0.6))),
        row=1, col=1,
    )
if not dd_exit_px.empty:
    fig_deep.add_trace(
        go.Scatter(x=dd_exit_px.index, y=dd_exit_px.values * 1.015,
                   mode="markers", name="Sell",
                   marker=dict(symbol="triangle-down", size=9,
                               color=_COLOURS["sell"],
                               line=dict(color="white", width=0.6))),
        row=1, col=1,
    )

# Indicator panel
if ind_primary in feat_dd.columns:
    fig_deep.add_trace(
        go.Scatter(x=feat_dd.index, y=feat_dd[ind_primary],
                   mode="lines", name=ind_primary,
                   line=dict(color=deep_colour, width=1.6)),
        row=2, col=1,
    )

if ind_secondary and ind_secondary in feat_dd.columns:
    fig_deep.add_trace(
        go.Scatter(x=feat_dd.index, y=feat_dd[ind_secondary],
                   mode="lines", name=ind_secondary,
                   line=dict(color=_COLOURS["sma_slow"], width=1.6, dash="dot")),
        row=2, col=1,
    )

# Reference lines for RSI
if deep_signal == "RSI (>50)":
    for level, label in [(30, "Oversold"), (50, "Midline"), (70, "Overbought")]:
        fig_deep.add_hline(
            y=level, line_dash="dot",
            line_color="#555" if level == 50 else ("#E74C3C" if level == 70 else "#27AE60"),
            annotation_text=label,
            annotation_position="right",
            row=2, col=1,
        )

if deep_signal == "Momentum (ROC>0)":
    fig_deep.add_hline(y=0, line_dash="dot", line_color="#555",
                       annotation_text="Zero", row=2, col=1)

fig_deep.update_layout(
    height        = 520,
    hovermode     = "x unified",
    legend        = dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    margin        = dict(l=0, r=0, t=30, b=0),
    plot_bgcolor  = "#0e1117",
    paper_bgcolor = "#0e1117",
    font_color    = "#fafafa",
)
fig_deep.update_xaxes(showgrid=True, gridcolor="#1e2130")
fig_deep.update_yaxes(showgrid=True, gridcolor="#1e2130", zeroline=False)

st.plotly_chart(fig_deep, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small>⚠️ For educational purposes only. "
    "Past performance is not indicative of future results.</small>",
    unsafe_allow_html=True,
)
