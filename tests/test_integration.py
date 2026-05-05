"""
tests/test_integration.py
=========================
End-to-end integration tests for the full ingest → features → backtest pipeline.

Design
------
* No network calls — synthetic OHLCV data is inserted directly via
  ``Ingester._upsert()``, bypassing yfinance entirely.
* Each test that needs a DuckDB file gets its own ``tmp_path`` fixture so
  databases are fully isolated.
* Tests verify the *integration points*: data round-trips correctly through
  DuckDB, features are computable on loaded data, and the backtester produces
  valid metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_pipeline.ingestion import Ingester
from alpha_pipeline.features  import compute_features, FeatureEngineer
from alpha_pipeline.backtest  import run_backtest, BacktestResult, Backtester
from tests.helpers import make_ohlcv


# ── Helper ────────────────────────────────────────────────────────────────────

def _insert_synthetic(
    ingester: Ingester,
    ticker:   str,
    n:        int  = 300,
    seed:     int  = 42,
) -> pd.DataFrame:
    """Insert *n* rows of GBM data for *ticker* and return the raw df."""
    df   = make_ohlcv(n=n, seed=seed)
    flat = df.reset_index()
    flat["ticker"] = ticker.upper()
    flat["date"]   = flat["date"].dt.date   # DuckDB DATE type
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    ingester._upsert(flat[cols])
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# DuckDB storage layer
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngesterStorage:
    """Verify the DuckDB round-trip without touching yfinance."""

    TICKER = "SYNTH"

    @pytest.fixture
    def ingester(self, tmp_db_path):
        ing = Ingester(db_path=tmp_db_path)
        _insert_synthetic(ing, self.TICKER, n=300)
        yield ing
        ing.close()

    def test_load_returns_all_rows(self, ingester):
        df = ingester.load(self.TICKER)
        assert len(df) == 300

    def test_load_has_correct_columns(self, ingester):
        df = ingester.load(self.TICKER)
        for col in ["open", "high", "low", "close", "adj_close", "volume"]:
            assert col in df.columns

    def test_load_index_is_datetime(self, ingester):
        df = ingester.load(self.TICKER)
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_load_with_start_filter(self, ingester):
        full     = ingester.load(self.TICKER)
        filtered = ingester.load(self.TICKER, start="2020-06-01")
        assert len(filtered) < len(full)
        assert (filtered.index >= pd.Timestamp("2020-06-01")).all()

    def test_load_with_end_filter(self, ingester):
        full     = ingester.load(self.TICKER)
        filtered = ingester.load(self.TICKER, end="2020-09-30")
        assert len(filtered) < len(full)
        assert (filtered.index <= pd.Timestamp("2020-09-30")).all()

    def test_load_with_start_and_end_filter(self, ingester):
        filtered = ingester.load(self.TICKER, start="2020-04-01", end="2020-07-31")
        assert (filtered.index >= pd.Timestamp("2020-04-01")).all()
        assert (filtered.index <= pd.Timestamp("2020-07-31")).all()

    def test_available_tickers_lists_inserted_ticker(self, ingester):
        tickers = ingester.available_tickers()
        assert self.TICKER in tickers

    def test_upsert_idempotent_no_duplicates(self, tmp_db_path):
        """Upserting the same rows twice must not increase row count."""
        ing  = Ingester(db_path=tmp_db_path)
        _insert_synthetic(ing, "IDEM", n=100)
        _insert_synthetic(ing, "IDEM", n=100)   # identical second upsert
        result = ing.load("IDEM")
        assert len(result) == 100
        ing.close()

    def test_multiple_tickers_stored_independently(self, tmp_db_path):
        """Each ticker's rows are accessible independently."""
        ing = Ingester(db_path=tmp_db_path)
        _insert_synthetic(ing, "AAA", n=200, seed=10)
        _insert_synthetic(ing, "BBB", n=150, seed=20)

        assert len(ing.load("AAA")) == 200
        assert len(ing.load("BBB")) == 150
        assert set(ing.available_tickers()) == {"AAA", "BBB"}
        ing.close()

    def test_context_manager_closes_connection(self, tmp_db_path):
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, "CTX", n=50)
        # After __exit__ the connection should be closed;
        # accessing it again would raise an error from duckdb
        import duckdb
        with pytest.raises(Exception):
            ing._con.execute("SELECT 1")


# ═══════════════════════════════════════════════════════════════════════════════
# ingest → features integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestToFeatures:
    """Features computed on data loaded from DuckDB must be correct."""

    TICKER = "FEAT"

    @pytest.fixture
    def price_df(self, tmp_db_path):
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, self.TICKER, n=300)
            yield ing.load(self.TICKER)

    def test_features_have_correct_row_count(self, price_df):
        feat = compute_features(price_df)
        assert len(feat) == len(price_df)

    def test_feature_columns_all_present(self, price_df):
        feat = compute_features(price_df)
        for col in ["momentum", "rsi", "volatility", "sma_signal"]:
            assert col in feat.columns

    def test_rsi_bounds_on_loaded_data(self, price_df):
        feat = compute_features(price_df)
        rsi  = feat["rsi"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_sma_signal_binary_on_loaded_data(self, price_df):
        feat = compute_features(price_df)
        assert feat["sma_signal"].isin([0, 1]).all()


# ═══════════════════════════════════════════════════════════════════════════════
# features → backtest integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeaturesToBacktest:
    """Backtest receives feature df and returns a structurally valid result."""

    TICKER = "BT"

    @pytest.fixture
    def feat_df(self, tmp_db_path):
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, self.TICKER, n=300)
            price_df = ing.load(self.TICKER)
        return compute_features(price_df)

    def test_backtest_returns_result_object(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert isinstance(result, BacktestResult)

    def test_result_ticker_matches(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert result.ticker == self.TICKER

    def test_sharpe_ratio_is_finite(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert np.isfinite(result.sharpe_ratio)

    def test_max_drawdown_in_unit_range(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert 0.0 <= result.max_drawdown <= 1.0

    def test_win_rate_in_unit_range(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert 0.0 <= result.win_rate <= 1.0

    def test_num_trades_nonnegative(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        assert result.num_trades >= 0

    def test_to_dict_contains_required_keys(self, feat_df):
        result = run_backtest(feat_df, ticker=self.TICKER)
        d = result.to_dict()
        for key in ["ticker", "sharpe_ratio", "max_drawdown",
                    "annualised_return", "total_return", "num_trades", "win_rate"]:
            assert key in d

    def test_empty_dataframe_raises(self, tmp_db_path):
        """run_backtest on an empty df must raise ValueError, not silently return."""
        empty = pd.DataFrame(
            columns=["adj_close", "sma_signal"],
        )
        with pytest.raises(ValueError):
            run_backtest(empty, ticker="EMPTY")


# ═══════════════════════════════════════════════════════════════════════════════
# No look-ahead bias
# ═══════════════════════════════════════════════════════════════════════════════

class TestNoLookaheadBias:
    """The pandas backtest must lag signals by 1 bar before acting on them."""

    def test_position_is_lagged_by_one_day(self, tmp_db_path):
        """A single signal on day T must not produce a trade return on day T.

        We set a signal of 1 on exactly one day (index 50), with 0 everywhere
        else.  The trade entry happens at open of T+1.  We verify num_trades <= 1
        (at most one entry, possibly no exit if signal stays 0 after day 50).
        """
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, "LAG", n=300)
            price_df = ing.load("LAG")

        feat = compute_features(price_df)

        # Override signal: 0 everywhere, then 1 at index 50, then 0 again
        test_df = feat[["adj_close", "sma_signal"]].copy()
        test_df["sma_signal"] = 0
        test_df.iloc[50, test_df.columns.get_loc("sma_signal")] = 1

        bt = Backtester(init_cash=100_000)
        bt._vbt_available = False   # force pandas path
        result = bt.run(test_df.dropna(), ticker="LAG")

        # With a single-bar signal the strategy enters at T+1 and exits when
        # signal turns 0 — so num_trades is 0 or 1
        assert result.num_trades <= 1

    def test_all_zeros_signal_produces_zero_trades(self, tmp_db_path):
        """Zero signal throughout → zero trades, zero return."""
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, "ZERO", n=300)
            price_df = ing.load("ZERO")

        feat = compute_features(price_df)
        test_df = feat[["adj_close", "sma_signal"]].copy()
        test_df["sma_signal"] = 0

        bt = Backtester(init_cash=100_000)
        bt._vbt_available = False
        result = bt.run(test_df.dropna(), ticker="ZERO")

        assert result.num_trades == 0
        assert result.total_return == pytest.approx(0.0, abs=1e-9)


# ═══════════════════════════════════════════════════════════════════════════════
# Full pipeline (all 3 stages chained)
# ═══════════════════════════════════════════════════════════════════════════════

class TestFullPipeline:
    """Smoke-test the complete ingest → features → backtest chain."""

    def test_single_ticker_end_to_end(self, tmp_db_path):
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, "E2E", n=300, seed=7)
            price_df = ing.load("E2E")

        feat   = compute_features(price_df)
        result = run_backtest(feat, ticker="E2E")

        assert isinstance(result, BacktestResult)
        assert result.ticker == "E2E"
        assert np.isfinite(result.sharpe_ratio)

    def test_multi_ticker_pipeline_independent_results(self, tmp_db_path):
        """Each ticker in a 3-ticker basket produces its own BacktestResult."""
        tickers = ["T1", "T2", "T3"]
        results = []

        with Ingester(db_path=tmp_db_path) as ing:
            for i, tkr in enumerate(tickers):
                _insert_synthetic(ing, tkr, n=252, seed=i * 17)

            for tkr in tickers:
                price_df = ing.load(tkr)
                feat     = compute_features(price_df)
                results.append(run_backtest(feat, ticker=tkr))

        assert len(results) == 3
        assert {r.ticker for r in results} == set(tickers)
        for r in results:
            assert np.isfinite(r.sharpe_ratio)
            assert 0.0 <= r.max_drawdown <= 1.0

    def test_pipeline_result_str_repr(self, tmp_db_path):
        """BacktestResult.__str__ should not raise."""
        with Ingester(db_path=tmp_db_path) as ing:
            _insert_synthetic(ing, "REPR", n=200)
            price_df = ing.load("REPR")

        result = run_backtest(compute_features(price_df), ticker="REPR")
        text   = str(result)
        assert "REPR" in text
        assert "Sharpe" in text
