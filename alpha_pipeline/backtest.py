"""
backtest.py
===========
Vectorised SMA-crossover backtest engine.

Uses ``vectorbt`` when available; automatically falls back to a pure-pandas
implementation that produces equivalent metrics.

Metrics
-------
* Sharpe ratio  (annualised, Rf = 0)
* Max drawdown  (positive decimal)
* Annualised return (CAGR)
* Total return
* Number of round-trip trades
* Win rate

Typical usage
-------------
>>> from alpha_pipeline.backtest import run_backtest
>>> result = run_backtest(feature_df, ticker="AAPL")
>>> print(result)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ANNUALISATION_FACTOR = 252.0
_RISK_FREE_RATE       = 0.0


@dataclass
class BacktestResult:
    """Performance metrics for a single backtest run.

    Attributes
    ----------
    ticker            : Ticker symbol.
    sharpe_ratio      : Annualised Sharpe ratio (Rf = 0).
    max_drawdown      : Peak-to-trough drawdown expressed as a positive decimal.
    annualised_return : CAGR of the strategy.
    total_return      : Cumulative strategy return over the backtest window.
    num_trades        : Number of round-trip trades executed.
    win_rate          : Fraction of profitable round-trip trades.
    extra             : Arbitrary extra metrics (e.g. engine name).
    """

    ticker:            str
    sharpe_ratio:      float
    max_drawdown:      float
    annualised_return: float
    total_return:      float
    num_trades:        int
    win_rate:          float
    extra: Dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"BacktestResult({self.ticker})\n"
            f"  Sharpe Ratio       : {self.sharpe_ratio:+.3f}\n"
            f"  Max Drawdown       : {self.max_drawdown:.2%}\n"
            f"  Annualised Return  : {self.annualised_return:+.2%}\n"
            f"  Total Return       : {self.total_return:+.2%}\n"
            f"  Trades             : {self.num_trades}\n"
            f"  Win Rate           : {self.win_rate:.1%}"
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "ticker":            self.ticker,
            "sharpe_ratio":      round(self.sharpe_ratio, 4),
            "max_drawdown":      round(self.max_drawdown, 4),
            "annualised_return": round(self.annualised_return, 4),
            "total_return":      round(self.total_return, 4),
            "num_trades":        self.num_trades,
            "win_rate":          round(self.win_rate, 4),
        }


class Backtester:
    """Run a vectorised SMA-crossover backtest.

    Parameters
    ----------
    init_cash : Starting portfolio value in USD.
    fees      : Round-trip commission as a decimal (e.g. 0.001 = 10 bps).
    slippage  : One-way slippage as a decimal (e.g. 0.0005 = 5 bps).
    """

    def __init__(
        self,
        init_cash: float = 100_000.0,
        fees:      float = 0.001,
        slippage:  float = 0.0005,
    ) -> None:
        self.init_cash      = init_cash
        self.fees           = fees
        self.slippage       = slippage
        self._vbt_available = self._check_vbt()

    def run(
        self,
        df:         pd.DataFrame,
        ticker:     str = "UNKNOWN",
        price_col:  str = "adj_close",
        signal_col: str = "sma_signal",
    ) -> BacktestResult:
        """Execute the backtest on a feature-enriched DataFrame.

        Parameters
        ----------
        df         : DataFrame indexed by ``date`` with price + signal columns.
        ticker     : Label for the returned result.
        price_col  : Column containing the price series.
        signal_col : Column containing the entry signal (1 = long, 0 = flat).
        """
        df_clean = df[[price_col, signal_col]].dropna()
        if df_clean.empty:
            raise ValueError(
                f"No valid rows after dropping NaN in {[price_col, signal_col]}"
            )

        prices = df_clean[price_col].astype(float)
        signal = df_clean[signal_col].astype(int)

        if self._vbt_available:
            logger.info("Running vectorbt backtest for %s", ticker)
            return self._run_vbt(prices, signal, ticker)

        logger.info("vectorbt not found — using pandas fallback for %s", ticker)
        return self._run_pandas(prices, signal, ticker)

    # ── vectorbt engine ───────────────────────────────────────────────────────

    def _run_vbt(
        self, prices: pd.Series, signal: pd.Series, ticker: str
    ) -> BacktestResult:
        import vectorbt as vbt  # type: ignore

        entries = (signal == 1) & (signal.shift(1, fill_value=0) == 0)
        exits   = (signal == 0) & (signal.shift(1, fill_value=1) == 1)

        pf = vbt.Portfolio.from_signals(
            close    = prices,
            entries  = entries,
            exits    = exits,
            init_cash= self.init_cash,
            fees     = self.fees,
            slippage = self.slippage,
            freq     = "D",
        )
        stats = pf.stats()

        sharpe    = float(stats.get("Sharpe Ratio", np.nan))
        max_dd    = abs(float(stats.get("Max Drawdown [%]", np.nan))) / 100.0
        total_ret = float(stats.get("Total Return [%]", np.nan)) / 100.0
        n_trades  = int(stats.get("Total Trades", 0))
        win_rate  = float(stats.get("Win Rate [%]", np.nan)) / 100.0
        n_years   = len(prices) / _ANNUALISATION_FACTOR
        ann_ret   = (1 + total_ret) ** (1 / max(n_years, 1e-9)) - 1 if not np.isnan(total_ret) else np.nan

        return BacktestResult(
            ticker=ticker, sharpe_ratio=sharpe, max_drawdown=max_dd,
            annualised_return=ann_ret, total_return=total_ret,
            num_trades=n_trades, win_rate=win_rate,
            extra={"engine": "vectorbt"},
        )

    # ── pandas fallback engine ────────────────────────────────────────────────

    def _run_pandas(
        self, prices: pd.Series, signal: pd.Series, ticker: str
    ) -> BacktestResult:
        """Fully vectorised pandas backtest — no external deps required."""
        ret      = prices.pct_change().fillna(0.0)
        position = signal.shift(1, fill_value=0).astype(float)  # lag 1 → no look-ahead
        cost     = position.diff().abs().fillna(0.0) * (self.fees + self.slippage)
        strat_ret = position * ret - cost

        total_return = float((1 + strat_ret).prod() - 1)
        n_years      = len(prices) / _ANNUALISATION_FACTOR
        ann_ret      = (1 + total_return) ** (1 / max(n_years, 1e-9)) - 1

        excess = strat_ret - _RISK_FREE_RATE / _ANNUALISATION_FACTOR
        sharpe = (
            float(excess.mean() / excess.std() * np.sqrt(_ANNUALISATION_FACTOR))
            if excess.std() > 0 else 0.0
        )

        cum_ret     = (1 + strat_ret).cumprod()
        rolling_max = cum_ret.cummax()
        max_dd      = float(-((cum_ret - rolling_max) / rolling_max).min())

        entries  = (position == 1) & (position.shift(1, fill_value=0) == 0)
        exits    = (position == 0) & (position.shift(1, fill_value=1) == 1)
        n_trades = int(entries.sum())

        wins = 0
        if n_trades > 0:
            entry_idx = entries[entries].index
            exit_idx  = exits[exits].index
            for ei in entry_idx:
                future = exit_idx[exit_idx > ei]
                xi     = future[0] if len(future) else prices.index[-1]
                if prices[xi] > prices[ei]:
                    wins += 1
        win_rate = wins / max(n_trades, 1)

        return BacktestResult(
            ticker=ticker, sharpe_ratio=sharpe, max_drawdown=max_dd,
            annualised_return=ann_ret, total_return=total_return,
            num_trades=n_trades, win_rate=win_rate,
            extra={"engine": "pandas-fallback"},
        )

    @staticmethod
    def _check_vbt() -> bool:
        try:
            import vectorbt  # noqa: F401
            return True
        except ImportError:
            return False


def run_backtest(
    df:         pd.DataFrame,
    ticker:     str   = "UNKNOWN",
    price_col:  str   = "adj_close",
    signal_col: str   = "sma_signal",
    init_cash:  float = 100_000.0,
    fees:       float = 0.001,
    slippage:   float = 0.0005,
) -> BacktestResult:
    """One-shot convenience wrapper around :class:`Backtester`."""
    return Backtester(
        init_cash=init_cash, fees=fees, slippage=slippage
    ).run(df, ticker=ticker, price_col=price_col, signal_col=signal_col)
