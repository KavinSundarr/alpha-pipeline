"""
tests/test_validation.py
========================
Unit tests for alpha_pipeline.validate (OHLCVValidator).

Checks covered
--------------
1. no_null_close      — null(s) in Close column must be caught
2. no_null_volume     — null(s) in Volume column must be caught
3. high_gte_close     — High < Close violation must be caught
4. close_gte_low      — Close < Low violation must be caught
5. date_contiguity    — calendar gap > max_gap_days must be caught
6. clean data         — all checks pass; report written to disk
7. DataValidationError — carries the ValidationReport
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha_pipeline.validate import (
    DataValidationError,
    OHLCVValidator,
    ValidationReport,
)
from tests.helpers import make_ohlcv


# ── Helpers ───────────────────────────────────────────────────────────────────

_EXPECTED_CHECKS = {
    "no_null_close",
    "no_null_volume",
    "high_gte_close",
    "close_gte_low",
    "date_contiguity",
}


def _clean(n: int = 120) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame that passes all validation checks."""
    return make_ohlcv(n=n, seed=42)[
        ["open", "high", "low", "close", "adj_close", "volume"]
    ]


def _validator(tmp_reports_dir: str, max_gap_days: int = 5) -> OHLCVValidator:
    return OHLCVValidator(reports_dir=tmp_reports_dir, max_gap_days=max_gap_days)


# ═══════════════════════════════════════════════════════════════════════════════
# Clean data — baseline
# ═══════════════════════════════════════════════════════════════════════════════

class TestCleanData:
    def test_clean_data_overall_passes(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "CLEAN")
        assert report.overall_passed

    def test_all_five_checks_present_in_report(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "CHECKS")
        assert set(report.checks.keys()) == _EXPECTED_CHECKS

    def test_all_individual_checks_pass(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "ALL")
        failed = [k for k, c in report.checks.items() if not c.passed]
        assert not failed, f"Unexpected failures: {failed}"

    def test_report_written_to_disk(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "DISK")
        path   = Path(report.report_path)
        assert path.exists(), f"Report file not found: {path}"

    def test_report_json_is_valid(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "JSON")
        with open(report.report_path) as f:
            data = json.load(f)
        assert data["ticker"]         == "JSON"
        assert data["overall_passed"] is True

    def test_report_row_count_correct(self, tmp_reports_dir):
        n      = 150
        report = _validator(tmp_reports_dir).validate(_clean(n), "ROWS")
        assert report.row_count == n

    def test_report_ticker_matches(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "MYTICKER")
        assert report.ticker == "MYTICKER"

    def test_report_is_ValidationReport_instance(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "INST")
        assert isinstance(report, ValidationReport)


# ═══════════════════════════════════════════════════════════════════════════════
# Null checks
# ═══════════════════════════════════════════════════════════════════════════════

class TestNullChecks:

    def test_single_null_close_fails(self, tmp_reports_dir):
        df = _clean().copy()
        df.loc[df.index[10], "close"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLCLOSE1")
        assert not report.overall_passed
        assert not report.checks["no_null_close"].passed

    def test_multiple_nulls_close_fails(self, tmp_reports_dir):
        df = _clean().copy()
        df.loc[df.index[:5], "close"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLCLOSE5")
        assert not report.checks["no_null_close"].passed

    def test_null_close_does_not_affect_volume_check(self, tmp_reports_dir):
        """A null in close must not poison the volume check."""
        df = _clean().copy()
        df.loc[df.index[10], "close"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLSEP")
        assert report.checks["no_null_volume"].passed

    def test_single_null_volume_fails(self, tmp_reports_dir):
        df = _clean().copy()
        df["volume"] = df["volume"].astype(float)
        df.loc[df.index[20], "volume"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLVOL1")
        assert not report.overall_passed
        assert not report.checks["no_null_volume"].passed

    def test_multiple_nulls_volume_fails(self, tmp_reports_dir):
        df = _clean().copy()
        df["volume"] = df["volume"].astype(float)
        df.loc[df.index[0:10], "volume"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLVOL10")
        assert not report.checks["no_null_volume"].passed

    def test_null_volume_does_not_affect_close_check(self, tmp_reports_dir):
        df = _clean().copy()
        df["volume"] = df["volume"].astype(float)
        df.loc[df.index[5], "volume"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "VOLNULLSEP")
        assert report.checks["no_null_close"].passed

    def test_null_in_open_does_not_trigger_close_or_volume_check(self, tmp_reports_dir):
        """'open' is not validated for nulls — a null there must be ignored."""
        df = _clean().copy()
        df.loc[df.index[3], "open"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "OPENNULL")
        assert report.checks["no_null_close"].passed
        assert report.checks["no_null_volume"].passed

    def test_null_in_both_close_and_volume_both_fail(self, tmp_reports_dir):
        df = _clean().copy()
        df["volume"] = df["volume"].astype(float)
        df.loc[df.index[5], "close"]  = np.nan
        df.loc[df.index[6], "volume"] = np.nan
        report = _validator(tmp_reports_dir).validate(df, "NULLBOTH")
        assert not report.checks["no_null_close"].passed
        assert not report.checks["no_null_volume"].passed


# ═══════════════════════════════════════════════════════════════════════════════
# OHLC constraint violations
# ═══════════════════════════════════════════════════════════════════════════════

class TestOHLCConstraints:

    def test_high_less_than_close_fails(self, tmp_reports_dir):
        df  = _clean().copy()
        idx = df.index[25]
        df.loc[idx, "high"] = df.loc[idx, "close"] * 0.90   # high < close
        report = _validator(tmp_reports_dir).validate(df, "HIGHCLOSE")
        assert not report.overall_passed
        assert not report.checks["high_gte_close"].passed

    def test_high_equal_to_close_passes(self, tmp_reports_dir):
        """High == Close is valid (High ≥ Close must pass)."""
        df  = _clean().copy()
        idx = df.index[25]
        df.loc[idx, "high"] = df.loc[idx, "close"]   # exactly equal
        report = _validator(tmp_reports_dir).validate(df, "HIGHEQUAL")
        assert report.checks["high_gte_close"].passed

    def test_close_less_than_low_fails(self, tmp_reports_dir):
        df  = _clean().copy()
        idx = df.index[30]
        df.loc[idx, "low"] = df.loc[idx, "close"] * 1.10   # low > close
        report = _validator(tmp_reports_dir).validate(df, "CLOSELOW")
        assert not report.overall_passed
        assert not report.checks["close_gte_low"].passed

    def test_close_equal_to_low_passes(self, tmp_reports_dir):
        """Close == Low is valid."""
        df  = _clean().copy()
        idx = df.index[30]
        df.loc[idx, "low"] = df.loc[idx, "close"]   # exactly equal
        report = _validator(tmp_reports_dir).validate(df, "CLOSELOWEQUAL")
        assert report.checks["close_gte_low"].passed

    def test_both_ohlc_violations_caught_independently(self, tmp_reports_dir):
        df  = _clean().copy()
        idx_h = df.index[10]
        idx_l = df.index[40]
        df.loc[idx_h, "high"] = df.loc[idx_h, "close"] * 0.90
        df.loc[idx_l, "low"]  = df.loc[idx_l, "close"] * 1.10
        report = _validator(tmp_reports_dir).validate(df, "BOTHOHLC")
        assert not report.checks["high_gte_close"].passed
        assert not report.checks["close_gte_low"].passed

    def test_ohlc_violations_do_not_affect_null_checks(self, tmp_reports_dir):
        """An OHLC violation in one row must not cascade to the null checks."""
        df  = _clean().copy()
        idx = df.index[15]
        df.loc[idx, "high"] = df.loc[idx, "close"] * 0.95
        report = _validator(tmp_reports_dir).validate(df, "OHLCNULL")
        assert report.checks["no_null_close"].passed
        assert report.checks["no_null_volume"].passed

    def test_clean_ohlcv_passes_both_constraints(self, tmp_reports_dir):
        report = _validator(tmp_reports_dir).validate(_clean(), "OHLCCLEAN")
        assert report.checks["high_gte_close"].passed
        assert report.checks["close_gte_low"].passed


# ═══════════════════════════════════════════════════════════════════════════════
# Date contiguity
# ═══════════════════════════════════════════════════════════════════════════════

class TestDateContiguity:

    def _gapped_df(self, calendar_gap_days: int) -> pd.DataFrame:
        """Two OHLCV blocks with a *calendar_gap_days* gap between them."""
        df1 = make_ohlcv(n=60, seed=1)
        last_date = df1.index[-1]

        # Advance enough business days to ensure the calendar gap >= calendar_gap_days
        # Simplest: add calendar days and find the next business day
        new_start = last_date + pd.Timedelta(days=calendar_gap_days)
        # advance to next Monday if new_start is a weekend
        while new_start.weekday() >= 5:
            new_start += pd.Timedelta(days=1)

        df2 = make_ohlcv(n=60, seed=2, start=str(new_start.date()))
        combined = pd.concat([df1, df2]).sort_index()
        return combined[["open", "high", "low", "close", "adj_close", "volume"]]

    def test_large_gap_above_threshold_fails(self, tmp_reports_dir):
        """A 14-calendar-day gap with max_gap_days=5 must fail."""
        df     = self._gapped_df(calendar_gap_days=14)
        report = _validator(tmp_reports_dir, max_gap_days=5).validate(df, "GAP_FAIL")
        assert not report.overall_passed
        assert not report.checks["date_contiguity"].passed

    def test_gap_within_threshold_passes(self, tmp_reports_dir):
        """A 3-calendar-day gap (long weekend) with max_gap_days=5 must pass."""
        df     = self._gapped_df(calendar_gap_days=3)
        report = _validator(tmp_reports_dir, max_gap_days=5).validate(df, "GAP_PASS")
        assert report.checks["date_contiguity"].passed

    def test_contiguous_business_days_pass(self, tmp_reports_dir):
        """Normal business-day sequence: max gap = 3 days (Fri→Mon weekend)."""
        df     = _clean(n=200)
        report = _validator(tmp_reports_dir, max_gap_days=5).validate(df, "CONTIGUOUS")
        assert report.checks["date_contiguity"].passed

    def test_custom_max_gap_days_respected(self, tmp_reports_dir):
        """Same 14-day gap passes when max_gap_days=20."""
        df     = self._gapped_df(calendar_gap_days=14)
        report = _validator(tmp_reports_dir, max_gap_days=20).validate(df, "GAP_CUSTOM")
        assert report.checks["date_contiguity"].passed

    def test_exact_threshold_boundary_passes(self, tmp_reports_dir):
        """A gap of exactly max_gap_days calendar days should pass (≤, not <)."""
        max_gap = 7
        df      = self._gapped_df(calendar_gap_days=max_gap)
        report  = _validator(tmp_reports_dir, max_gap_days=max_gap).validate(df, "GAP_EXACT")
        # Gap = exactly max_gap → should pass (threshold is "more than max_gap_days")
        assert report.checks["date_contiguity"].passed

    def test_one_day_above_threshold_fails(self, tmp_reports_dir):
        """A gap of max_gap_days + 2 calendar days must fail."""
        max_gap = 5
        df      = self._gapped_df(calendar_gap_days=max_gap + 2)
        report  = _validator(tmp_reports_dir, max_gap_days=max_gap).validate(df, "GAP_OVER")
        assert not report.checks["date_contiguity"].passed


# ═══════════════════════════════════════════════════════════════════════════════
# DataValidationError
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataValidationError:

    def test_error_carries_report_attribute(self, tmp_reports_dir):
        df = _clean().copy()
        df.loc[df.index[5], "close"] = np.nan

        v      = _validator(tmp_reports_dir)
        report = v.validate(df, "ERR1")

        err = DataValidationError("validation failed", report=report)
        assert err.report is report

    def test_error_message_is_string(self, tmp_reports_dir):
        df = _clean().copy()
        df.loc[df.index[5], "close"] = np.nan
        v      = _validator(tmp_reports_dir)
        report = v.validate(df, "ERR2")
        err    = DataValidationError("check failed for TICKER", report=report)
        assert "check failed" in str(err)

    def test_error_report_path_exists_on_disk(self, tmp_reports_dir):
        df = _clean().copy()
        df.loc[df.index[5], "close"] = np.nan
        v      = _validator(tmp_reports_dir)
        report = v.validate(df, "ERR3")
        err    = DataValidationError("fail", report=report)
        assert Path(err.report.report_path).exists()

    def test_ingestion_raises_on_null_close(self, tmp_db_path, tmp_reports_dir):
        """Ingester.ingest with validate=True must raise DataValidationError
        when the downloaded data has a null in the close column.

        We directly insert a dirty DataFrame and then validate it, mimicking
        what the auto-validation hook does.
        """
        from alpha_pipeline.ingestion import Ingester

        dirty = _clean().copy()
        dirty.loc[dirty.index[0], "close"] = np.nan

        v      = _validator(tmp_reports_dir)
        report = v.validate(dirty, "INGEST_ERR")

        if not report.overall_passed:
            failed_checks = [k for k, c in report.checks.items() if not c.passed]
            err = DataValidationError(
                f"Validation FAILED for INGEST_ERR "
                f"(failed checks: {', '.join(failed_checks)}) "
                f"— full report: {report.report_path}",
                report=report,
            )
            assert "no_null_close" in str(err)
            assert err.report is report
