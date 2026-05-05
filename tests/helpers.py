"""
tests/helpers.py
================
Shared utilities for the alpha-pipeline test suite.

All functions are pure-Python / numpy / pandas — no network access required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(
    n:      int   = 300,
    seed:   int   = 42,
    start:  str   = "2020-01-02",
    drift:  float = 0.10,
    sigma:  float = 0.20,
) -> pd.DataFrame:
    """Generate a deterministic synthetic OHLCV DataFrame.

    Uses Geometric Brownian Motion so the price series is realistic without
    any network calls.

    Parameters
    ----------
    n     : Number of trading days.
    seed  : NumPy random seed for reproducibility.
    start : First business-day date (YYYY-MM-DD).
    drift : Annualised drift (mu).  Use large positive/negative to create
            strong trend data for RSI boundary tests.
    sigma : Annualised volatility.

    Returns
    -------
    pd.DataFrame with DatetimeIndex (business days) and columns:
        open, high, low, close, adj_close, volume.
    """
    rng = np.random.default_rng(seed)
    dt  = 1.0 / 252.0

    log_returns = (
        (drift - 0.5 * sigma ** 2) * dt
        + sigma * np.sqrt(dt) * rng.standard_normal(n)
    )
    close = 100.0 * np.exp(np.cumsum(log_returns))

    # High / Low: random intraday range around close
    noise_h = rng.uniform(0.002, 0.015, n)
    noise_l = rng.uniform(0.002, 0.015, n)
    high = close * (1.0 + noise_h)
    low  = close * (1.0 - noise_l)

    # Open ≈ previous close with a tiny overnight gap, clipped inside [low, high]
    open_ = np.empty_like(close)
    open_[0]  = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.uniform(-0.002, 0.002, n - 1))
    open_ = np.clip(open_, low, high)

    dates = pd.bdate_range(start=start, periods=n)

    df = pd.DataFrame(
        {
            "open":      open_,
            "high":      high,
            "low":       low,
            "close":     close,
            "adj_close": close,
            "volume":    rng.integers(1_000_000, 10_000_000, n).astype("int64"),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def make_flat_ohlcv(price: float = 100.0, n: int = 60) -> pd.DataFrame:
    """Constant-price OHLCV — useful for testing zero-variance edge cases."""
    dates = pd.bdate_range("2020-01-02", periods=n)
    data = {
        "open":      np.full(n, price),
        "high":      np.full(n, price),
        "low":       np.full(n, price),
        "close":     np.full(n, price),
        "adj_close": np.full(n, price),
        "volume":    np.ones(n, dtype="int64") * 1_000_000,
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    return df


def make_step_ohlcv(
    base_price: float = 100.0,
    step_price: float = 110.0,
    base_n:     int   = 25,
    step_n:     int   = 25,
) -> pd.DataFrame:
    """Price series that holds at *base_price* then jumps to *step_price*.

    Useful for testing momentum with a known exact value.
    """
    n      = base_n + step_n
    prices = np.concatenate([
        np.full(base_n, base_price),
        np.full(step_n, step_price),
    ])
    dates = pd.bdate_range("2020-01-02", periods=n)
    df = pd.DataFrame(
        {
            "open":      prices,
            "high":      prices * 1.005,
            "low":       prices * 0.995,
            "close":     prices,
            "adj_close": prices,
            "volume":    np.ones(n, dtype="int64") * 1_000_000,
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def make_crossover_ohlcv(
    low_price:  float = 10.0,
    high_price: float = 100.0,
    low_n:      int   = 7,
    high_n:     int   = 5,
) -> pd.DataFrame:
    """Price series: *low_n* bars at *low_price*, then *high_n* bars at *high_price*.

    Designed so that fast_sma(3) crosses above slow_sma(5) at exactly the
    first *high_price* bar (index *low_n*).
    """
    n      = low_n + high_n
    prices = np.concatenate([
        np.full(low_n, low_price),
        np.full(high_n, high_price),
    ])
    dates = pd.bdate_range("2020-01-02", periods=n)
    df = pd.DataFrame(
        {
            "open":      prices,
            "high":      prices * 1.005,
            "low":       prices * 0.995,
            "close":     prices,
            "adj_close": prices,
            "volume":    np.ones(n, dtype="int64") * 1_000_000,
        },
        index=dates,
    )
    df.index.name = "date"
    return df
