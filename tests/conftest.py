"""
tests/conftest.py
=================
Shared pytest fixtures for the alpha-pipeline test suite.

All fixtures produce data deterministically from NumPy seeds — no network
access is ever required.
"""

from __future__ import annotations

import pytest
import pandas as pd

from tests.helpers import make_ohlcv


# ── OHLCV data fixtures ───────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic_ohlcv() -> pd.DataFrame:
    """300-day GBM OHLCV DataFrame with a neutral drift."""
    return make_ohlcv(n=300, seed=42, drift=0.10, sigma=0.20)


@pytest.fixture(scope="session")
def uptrend_ohlcv() -> pd.DataFrame:
    """200-day strongly trending-up series.

    drift=1.5, sigma=0.20 gives ~35% down-days so avg_loss > 0 and RSI is
    always well-defined, while the strong positive drift keeps RSI median > 60.
    """
    return make_ohlcv(n=200, seed=99, drift=1.5, sigma=0.20)


@pytest.fixture(scope="session")
def downtrend_ohlcv() -> pd.DataFrame:
    """200-day strongly trending-down series.

    drift=-1.5, sigma=0.20 mirrors the uptrend fixture in the opposite
    direction; RSI median should be comfortably below 40.
    """
    return make_ohlcv(n=200, seed=77, drift=-1.5, sigma=0.20)


# ── Filesystem fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def tmp_db_path(tmp_path) -> str:
    """Fresh temporary DuckDB path — isolated per test."""
    return str(tmp_path / "test_prices.duckdb")


@pytest.fixture
def tmp_reports_dir(tmp_path) -> str:
    """Temporary directory for OHLCVValidator JSON reports."""
    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    return str(reports)
