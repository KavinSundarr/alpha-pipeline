"""
features.py
===========
Vectorised feature engineering on top of OHLCV price data.

Features
--------
* momentum   – Rate-of-change (ROC-20)
* rsi        – RSI-14 (Wilder EMA smoothing)
* volatility – Rolling 20-day annualised realised volatility
* sma_signal – Binary SMA crossover: 1 when fast > slow, else 0

Typical usage
-------------
>>> from alpha_pipeline.features import compute_features
>>> enriched = compute_features(price_df)
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_MOM_WINDOW: int   = 20
_DEFAULT_RSI_WINDOW: int   = 14
_DEFAULT_VOL_WINDOW: int   = 20
_ANNUALISATION_FACTOR: float = 252.0
_DEFAULT_SMA_FAST: int     = 20
_DEFAULT_SMA_SLOW: int     = 50


class FeatureEngineer:
    """Compute a suite of technical features from OHLCV price data.

    Parameters
    ----------
    mom_window : Look-back window for momentum / ROC.
    rsi_window : Period for RSI.
    vol_window : Rolling window for realised volatility.
    sma_fast   : Short moving-average window for crossover signal.
    sma_slow   : Long moving-average window for crossover signal.
    """

    def __init__(
        self,
        mom_window: int = _DEFAULT_MOM_WINDOW,
        rsi_window: int = _DEFAULT_RSI_WINDOW,
        vol_window: int = _DEFAULT_VOL_WINDOW,
        sma_fast:   int = _DEFAULT_SMA_FAST,
        sma_slow:   int = _DEFAULT_SMA_SLOW,
    ) -> None:
        self.mom_window = mom_window
        self.rsi_window = rsi_window
        self.vol_window = vol_window
        self.sma_fast   = sma_fast
        self.sma_slow   = sma_slow

    def compute(self, df: pd.DataFrame, price_col: str = "adj_close") -> pd.DataFrame:
        """Compute all features and return an enriched DataFrame.

        Parameters
        ----------
        df        : OHLCV DataFrame indexed by ``date``.
        price_col : Column to use as the closing price series.

        Returns
        -------
        pd.DataFrame with added columns:
            momentum, rsi, volatility, sma_fast_val, sma_slow_val, sma_signal.
        """
        if price_col not in df.columns:
            raise ValueError(
                f"Column '{price_col}' not found. Available: {list(df.columns)}"
            )

        out    = df.copy()
        prices = out[price_col].astype(float)

        out["momentum"]     = self._momentum(prices)
        out["rsi"]          = self._rsi(prices)
        out["volatility"]   = self._rolling_volatility(prices)
        out["sma_fast_val"] = prices.rolling(self.sma_fast).mean()
        out["sma_slow_val"] = prices.rolling(self.sma_slow).mean()
        out["sma_signal"]   = self._sma_crossover(out["sma_fast_val"], out["sma_slow_val"])

        logger.debug("Features computed: %d rows", len(out))
        return out

    # ── Individual feature methods ────────────────────────────────────────────

    def _momentum(self, prices: pd.Series) -> pd.Series:
        """Rate-of-change: ``(P_t / P_{t-n}) - 1``."""
        return prices.pct_change(periods=self.mom_window).rename("momentum")

    def _rsi(self, prices: pd.Series) -> pd.Series:
        """Wilder-smoothed RSI in [0, 100]."""
        delta    = prices.diff()
        gain     = delta.clip(lower=0.0)
        loss     = (-delta).clip(lower=0.0)
        alpha    = 1.0 / self.rsi_window
        avg_gain = gain.ewm(alpha=alpha, min_periods=self.rsi_window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, min_periods=self.rsi_window, adjust=False).mean()
        rs       = avg_gain / avg_loss.replace(0.0, np.nan)
        return (100.0 - (100.0 / (1.0 + rs))).rename("rsi")

    def _rolling_volatility(self, prices: pd.Series) -> pd.Series:
        """Annualised rolling realised volatility: ``std(log_ret) × √252``."""
        log_returns = np.log(prices / prices.shift(1))
        vol = log_returns.rolling(self.vol_window).std() * np.sqrt(_ANNUALISATION_FACTOR)
        return vol.rename("volatility")

    @staticmethod
    def _sma_crossover(fast: pd.Series, slow: pd.Series) -> pd.Series:
        """Return 1 when fast SMA > slow SMA, else 0."""
        return (fast > slow).astype(int).rename("sma_signal")


def compute_features(
    df: pd.DataFrame,
    price_col: str  = "adj_close",
    mom_window: int = _DEFAULT_MOM_WINDOW,
    rsi_window: int = _DEFAULT_RSI_WINDOW,
    vol_window: int = _DEFAULT_VOL_WINDOW,
    sma_fast:   int = _DEFAULT_SMA_FAST,
    sma_slow:   int = _DEFAULT_SMA_SLOW,
) -> pd.DataFrame:
    """Module-level convenience wrapper around :class:`FeatureEngineer`."""
    return FeatureEngineer(
        mom_window=mom_window, rsi_window=rsi_window,
        vol_window=vol_window, sma_fast=sma_fast, sma_slow=sma_slow,
    ).compute(df, price_col=price_col)
