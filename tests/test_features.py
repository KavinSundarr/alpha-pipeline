"""
tests/test_features.py
======================
Unit tests for alpha_pipeline.features.

Covers
------
* RSI:         bounds [0, 100], up/downtrend behaviour, warm-up NaN rows
* Momentum:    exact value on known data, zero for flat prices, pct_change identity
* SMA Signal:  crossover fires at exact known index, flat stays 0, binary output
* Volatility:  non-negative, zero for constant prices, annualisation formula
* compute_features: column completeness, length preservation, custom windows
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_pipeline.features import FeatureEngineer, compute_features
from tests.helpers import make_ohlcv, make_flat_ohlcv, make_step_ohlcv, make_crossover_ohlcv


# ═══════════════════════════════════════════════════════════════════════════════
# RSI
# ═══════════════════════════════════════════════════════════════════════════════

class TestRSI:
    """RSI-14 (Wilder EMA)."""

    def test_rsi_always_between_0_and_100(self, synthetic_ohlcv):
        """All non-NaN RSI values must lie in [0, 100]."""
        feat = FeatureEngineer().compute(synthetic_ohlcv)
        rsi  = feat["rsi"].dropna()

        assert len(rsi) > 0, "No non-NaN RSI values found"
        assert (rsi >= 0.0).all(),   f"RSI below 0: {rsi[rsi < 0].tolist()}"
        assert (rsi <= 100.0).all(), f"RSI above 100: {rsi[rsi > 100].tolist()}"

    def test_rsi_uptrend_median_above_60(self, uptrend_ohlcv):
        """Strong uptrend → RSI should spend most of its time well above 60."""
        feat   = FeatureEngineer(rsi_window=14).compute(uptrend_ohlcv)
        median = feat["rsi"].dropna().median()
        assert median > 60, (
            f"Expected median RSI > 60 for strong uptrend, got {median:.1f}"
        )

    def test_rsi_downtrend_median_below_40(self, downtrend_ohlcv):
        """Strong downtrend → RSI should spend most of its time well below 40."""
        feat   = FeatureEngineer(rsi_window=14).compute(downtrend_ohlcv)
        median = feat["rsi"].dropna().median()
        assert median < 40, (
            f"Expected median RSI < 40 for strong downtrend, got {median:.1f}"
        )

    def test_rsi_warmup_rows_are_nan(self, synthetic_ohlcv):
        """The first rsi_window rows should all be NaN (min_periods not met)."""
        window = 14
        feat   = FeatureEngineer(rsi_window=window).compute(synthetic_ohlcv)
        assert feat["rsi"].iloc[:window].isna().all(), (
            f"Expected first {window} RSI values to be NaN"
        )

    def test_rsi_has_correct_column_name(self, synthetic_ohlcv):
        feat = FeatureEngineer().compute(synthetic_ohlcv)
        assert "rsi" in feat.columns

    def test_rsi_custom_window_warmup(self, synthetic_ohlcv):
        """Custom rsi_window=7 → first 7 rows NaN, row 7 onward has values."""
        window = 7
        feat   = FeatureEngineer(rsi_window=window).compute(synthetic_ohlcv)
        assert feat["rsi"].iloc[:window].isna().all()
        assert not np.isnan(feat["rsi"].iloc[window])

    def test_rsi_count_non_nan_reasonable(self, synthetic_ohlcv):
        """After warm-up we should have many valid RSI readings."""
        feat     = FeatureEngineer(rsi_window=14).compute(synthetic_ohlcv)
        n_valid  = feat["rsi"].notna().sum()
        n_total  = len(synthetic_ohlcv)
        assert n_valid >= n_total - 14 - 5  # allow small tolerance


# ═══════════════════════════════════════════════════════════════════════════════
# Momentum
# ═══════════════════════════════════════════════════════════════════════════════

class TestMomentum:
    """Rate-of-change: (P_t / P_{t-n}) - 1 with default window=20."""

    def test_momentum_exact_value_on_step_price(self):
        """Flat 100 → step to 110: momentum at the step must equal exactly +10%."""
        # base_n=25 so the step lands at index 25 (> mom_window=20)
        df  = make_step_ohlcv(base_price=100.0, step_price=110.0, base_n=25, step_n=25)
        fe  = FeatureEngineer(mom_window=20)
        feat = fe.compute(df)

        # At index 25: price=110, price[25-20]=price[5]=100 → momentum=(110/100)-1=0.10
        assert feat["momentum"].iloc[25] == pytest.approx(0.10, abs=1e-9)

    def test_momentum_exact_negative_value(self):
        """Downward step: 100 → 80 → momentum = -20%."""
        df  = make_step_ohlcv(base_price=100.0, step_price=80.0, base_n=25, step_n=25)
        fe  = FeatureEngineer(mom_window=20)
        feat = fe.compute(df)

        assert feat["momentum"].iloc[25] == pytest.approx(-0.20, abs=1e-9)

    def test_momentum_flat_prices_is_zero(self):
        """Constant price → pct_change always 0 after warm-up."""
        df  = make_flat_ohlcv(price=50.0, n=60)
        feat = FeatureEngineer(mom_window=20).compute(df)
        mom = feat["momentum"].dropna()
        assert (mom == pytest.approx(0.0, abs=1e-12)).all()

    def test_momentum_warmup_nans(self, synthetic_ohlcv):
        """pct_change(20) → first 20 rows must be NaN."""
        feat = FeatureEngineer(mom_window=20).compute(synthetic_ohlcv)
        assert feat["momentum"].iloc[:20].isna().all()

    def test_momentum_matches_pct_change_formula(self, synthetic_ohlcv):
        """Momentum column must exactly equal adj_close.pct_change(20)."""
        window = 20
        feat   = FeatureEngineer(mom_window=window).compute(synthetic_ohlcv)
        expected = synthetic_ohlcv["adj_close"].pct_change(periods=window)
        pd.testing.assert_series_equal(
            feat["momentum"].rename("m"),
            expected.rename("m"),
            check_names=False,
            rtol=1e-10,
        )

    def test_momentum_custom_window(self, synthetic_ohlcv):
        """Custom mom_window=5 → first 5 NaN, index 5 is valid."""
        feat = FeatureEngineer(mom_window=5).compute(synthetic_ohlcv)
        assert feat["momentum"].iloc[:5].isna().all()
        assert not np.isnan(feat["momentum"].iloc[5])

    def test_momentum_column_present(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        assert "momentum" in feat.columns


# ═══════════════════════════════════════════════════════════════════════════════
# SMA Crossover Signal
# ═══════════════════════════════════════════════════════════════════════════════

class TestSMACrossover:
    """Binary SMA crossover: 1 when fast SMA > slow SMA, else 0."""

    # ── known crossover geometry ──────────────────────────────────────────────
    # prices: [10]*7 + [100]*5,  sma_fast=3, sma_slow=5
    #
    # Index | price | fast(3) | slow(5) | signal
    #   0   |  10   |  NaN    |  NaN    |   0
    #   1   |  10   |  NaN    |  NaN    |   0
    #   2   |  10   |  10.0   |  NaN    |   0
    #   3   |  10   |  10.0   |  NaN    |   0
    #   4   |  10   |  10.0   |  10.0   |   0   (fast == slow → not strictly >)
    #   5   |  10   |  10.0   |  10.0   |   0
    #   6   |  10   |  10.0   |  10.0   |   0   (last low-price bar)
    #   7   | 100   |  40.0   |  28.0   |   1   ← crossover here (first high bar)
    #   8   | 100   |  70.0   |  46.0   |   1
    # ─────────────────────────────────────────────────────────────────────────

    def test_signal_fires_exactly_at_crossover_index(self):
        df   = make_crossover_ohlcv(low_price=10.0, high_price=100.0, low_n=7, high_n=5)
        feat = FeatureEngineer(sma_fast=3, sma_slow=5).compute(df)

        assert feat["sma_signal"].iloc[5] == 0, "signal should be 0 (flat prices, equal SMAs)"
        assert feat["sma_signal"].iloc[6] == 0, "signal should be 0 (last low-price bar)"
        assert feat["sma_signal"].iloc[7] == 1, "signal should be 1 at first high-price bar"
        assert feat["sma_signal"].iloc[8] == 1, "signal should remain 1 after crossover"

    def test_signal_pre_crossover_is_zero(self):
        df   = make_crossover_ohlcv()
        feat = FeatureEngineer(sma_fast=3, sma_slow=5).compute(df)
        # All rows before the first high-price bar (indices 0–6) must be 0
        assert (feat["sma_signal"].iloc[:7] == 0).all()

    def test_signal_flat_prices_always_zero(self):
        """Constant price → fast SMA == slow SMA → signal always 0."""
        df   = make_flat_ohlcv(price=42.0, n=80)
        feat = FeatureEngineer(sma_fast=5, sma_slow=20).compute(df)
        assert (feat["sma_signal"] == 0).all()

    def test_signal_is_binary(self, synthetic_ohlcv):
        """Signal column may only contain 0 or 1."""
        feat = FeatureEngineer().compute(synthetic_ohlcv)
        assert feat["sma_signal"].isin([0, 1]).all()

    def test_signal_matches_raw_sma_comparison(self, synthetic_ohlcv):
        """signal == (sma_fast_val > sma_slow_val) for every non-NaN row."""
        fe   = FeatureEngineer(sma_fast=10, sma_slow=30)
        feat = fe.compute(synthetic_ohlcv)

        valid = feat[["sma_fast_val", "sma_slow_val", "sma_signal"]].dropna()
        expected = (valid["sma_fast_val"] > valid["sma_slow_val"]).astype(int)
        pd.testing.assert_series_equal(
            valid["sma_signal"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_sma_values_columns_present(self, synthetic_ohlcv):
        feat = FeatureEngineer(sma_fast=10, sma_slow=30).compute(synthetic_ohlcv)
        assert "sma_fast_val" in feat.columns
        assert "sma_slow_val" in feat.columns

    def test_signal_column_present(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        assert "sma_signal" in feat.columns

    def test_sma_slow_warmup_nans(self, synthetic_ohlcv):
        """First sma_slow rows of sma_slow_val must be NaN."""
        sma_slow = 30
        feat = FeatureEngineer(sma_fast=10, sma_slow=sma_slow).compute(synthetic_ohlcv)
        assert feat["sma_slow_val"].iloc[:sma_slow - 1].isna().all()

    def test_sell_signal_after_downward_crossover(self):
        """Reverse crossover (high → low price): signal must flip back to 0."""
        # prices: [100]*7 + [10]*5 — fast SMA dips below slow SMA
        df = make_crossover_ohlcv(low_price=10.0, high_price=100.0, low_n=5, high_n=7)
        # Reverse the order so we start high and drop
        df_rev = df.copy()
        df_rev["adj_close"] = df["adj_close"].values[::-1]
        df_rev["close"]     = df_rev["adj_close"]

        feat = FeatureEngineer(sma_fast=3, sma_slow=5).compute(df_rev)
        # After the price drops (second half), fast SMA < slow SMA → signal = 0
        end_signals = feat["sma_signal"].iloc[-3:].values
        assert 0 in end_signals, "signal should return to 0 after downward crossover"


# ═══════════════════════════════════════════════════════════════════════════════
# Volatility
# ═══════════════════════════════════════════════════════════════════════════════

class TestVolatility:
    """Annualised rolling realised volatility: std(log_ret) × √252."""

    def test_volatility_always_nonnegative(self, synthetic_ohlcv):
        feat = FeatureEngineer().compute(synthetic_ohlcv)
        vol  = feat["volatility"].dropna()
        assert (vol >= 0.0).all(), f"Negative volatility found: {vol[vol < 0].tolist()}"

    def test_volatility_constant_price_is_zero(self):
        """Flat prices → log returns = 0 → rolling std = 0 → vol = 0."""
        df   = make_flat_ohlcv(price=100.0, n=60)
        feat = FeatureEngineer(vol_window=20).compute(df)
        vol  = feat["volatility"].dropna()
        assert (vol == pytest.approx(0.0, abs=1e-12)).all()

    def test_volatility_warmup_nans(self, synthetic_ohlcv):
        """First vol_window rows of volatility must be NaN."""
        window = 20
        feat   = FeatureEngineer(vol_window=window).compute(synthetic_ohlcv)
        # rolling(20).std() is NaN for the first 19 rows (min_periods default=1, but
        # std of a single point is NaN), so at minimum index 0 is NaN.
        # Check the first window-1 rows are all NaN.
        assert feat["volatility"].iloc[: window - 1].isna().all()

    def test_volatility_matches_manual_formula(self, synthetic_ohlcv):
        """Volatility column must exactly equal std(log_ret, w=20) × √252."""
        window = 20
        feat   = FeatureEngineer(vol_window=window).compute(synthetic_ohlcv)
        prices    = synthetic_ohlcv["adj_close"]
        log_ret   = np.log(prices / prices.shift(1))
        expected  = log_ret.rolling(window).std() * np.sqrt(252.0)
        pd.testing.assert_series_equal(
            feat["volatility"].rename("v"),
            expected.rename("v"),
            check_names=False,
            rtol=1e-10,
        )

    def test_volatility_column_present(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        assert "volatility" in feat.columns

    def test_high_sigma_data_has_higher_vol(self):
        """High-vol GBM should produce higher mean volatility than low-vol GBM."""
        df_lo  = make_ohlcv(n=300, seed=1, sigma=0.05)
        df_hi  = make_ohlcv(n=300, seed=1, sigma=0.50)
        feat_lo = FeatureEngineer(vol_window=20).compute(df_lo)
        feat_hi = FeatureEngineer(vol_window=20).compute(df_hi)
        assert feat_hi["volatility"].dropna().mean() > feat_lo["volatility"].dropna().mean()


# ═══════════════════════════════════════════════════════════════════════════════
# compute_features (module-level wrapper)
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeFeatures:
    EXPECTED_COLS = [
        "momentum", "rsi", "volatility",
        "sma_fast_val", "sma_slow_val", "sma_signal",
    ]

    def test_all_feature_columns_present(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        for col in self.EXPECTED_COLS:
            assert col in feat.columns, f"Missing column: {col}"

    def test_output_length_equals_input_length(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        assert len(feat) == len(synthetic_ohlcv)

    def test_index_preserved(self, synthetic_ohlcv):
        feat = compute_features(synthetic_ohlcv)
        pd.testing.assert_index_equal(feat.index, synthetic_ohlcv.index)

    def test_input_columns_preserved(self, synthetic_ohlcv):
        """Original OHLCV columns must still be present in output."""
        feat = compute_features(synthetic_ohlcv)
        for col in ["open", "high", "low", "close", "adj_close", "volume"]:
            assert col in feat.columns

    def test_missing_price_col_raises_value_error(self, synthetic_ohlcv):
        df_no_adj = synthetic_ohlcv.drop(columns=["adj_close"])
        with pytest.raises(ValueError, match="adj_close"):
            compute_features(df_no_adj)

    def test_custom_mom_window_warmup(self, synthetic_ohlcv):
        """mom_window=5 → first 5 NaN, index 5 valid."""
        feat = compute_features(synthetic_ohlcv, mom_window=5)
        assert feat["momentum"].iloc[:5].isna().all()
        assert not np.isnan(feat["momentum"].iloc[5])

    def test_custom_sma_windows_affect_signal(self, synthetic_ohlcv):
        """Different SMA windows must produce different signals."""
        feat_default = compute_features(synthetic_ohlcv, sma_fast=20, sma_slow=50)
        feat_custom  = compute_features(synthetic_ohlcv, sma_fast=5,  sma_slow=15)
        # Two different parameterisations will not produce identical signals
        assert not feat_default["sma_signal"].equals(feat_custom["sma_signal"])

    def test_feature_engineer_class_matches_module_function(self, synthetic_ohlcv):
        """Class API and module-level function must produce identical output."""
        feat_fn  = compute_features(synthetic_ohlcv, sma_fast=10, sma_slow=30)
        feat_cls = FeatureEngineer(sma_fast=10, sma_slow=30).compute(synthetic_ohlcv)
        pd.testing.assert_frame_equal(feat_fn, feat_cls)
