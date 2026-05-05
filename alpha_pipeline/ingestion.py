"""
ingestion.py
============
Download historical OHLCV price data via yfinance, validate it, and
persist it to a local DuckDB database.

After every successful download the data for each ticker is automatically
run through :class:`~alpha_pipeline.validate.OHLCVValidator`.  If any
check fails a :class:`~alpha_pipeline.validate.DataValidationError` is
raised with a clear message that includes the path to the JSON report so
the caller knows exactly what went wrong and where to look.

Validation can be disabled per-call by passing ``validate=False`` to
:meth:`Ingester.ingest` — useful in tests or when deliberately ingesting
known-dirty data for inspection.

Typical usage
-------------
>>> from alpha_pipeline.ingestion import Ingester
>>> ing = Ingester(db_path="data/prices.duckdb")
>>> ing.ingest(tickers=["AAPL", "MSFT"], start="2020-01-01", end="2024-12-31")
>>> df = ing.load("AAPL")
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import duckdb
import pandas as pd
import yfinance as yf

from alpha_pipeline.validate import DataValidationError, OHLCVValidator

logger = logging.getLogger(__name__)

# S3 destination for the DuckDB snapshot — overridable via env vars
_S3_BUCKET_DEFAULT = "alpha-pipeline-duckdb"
_S3_KEY_DEFAULT    = "data/prices.duckdb"

DEFAULT_TICKERS: List[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM",  "JNJ",  "SPY",
]

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ohlcv (
    ticker      VARCHAR  NOT NULL,
    date        DATE     NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    adj_close   DOUBLE,
    volume      BIGINT,
    PRIMARY KEY (ticker, date)
)
"""


class Ingester:
    """Download OHLCV data, validate it, and store it in DuckDB.

    Parameters
    ----------
    db_path:
        Path to the DuckDB file (created if it does not exist).
    reports_dir:
        Directory where validation JSON reports are written.
        Passed directly to :class:`~alpha_pipeline.validate.OHLCVValidator`.
    max_gap_days:
        Maximum tolerated calendar-day gap between consecutive trading
        dates.  Passed to the validator's ``date_contiguity`` check.
    """

    def __init__(
        self,
        db_path:      str = "data/prices.duckdb",
        reports_dir:  str = "reports",
        max_gap_days: int = 5,
    ) -> None:
        self.db_path     = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con        = duckdb.connect(str(self.db_path))
        self._con.execute(_CREATE_TABLE_SQL)
        self._validator  = OHLCVValidator(
            reports_dir  = reports_dir,
            max_gap_days = max_gap_days,
        )
        logger.info("DuckDB connected: %s", self.db_path)

    def ingest(
        self,
        tickers:     Optional[List[str]] = None,
        start:       str                 = "2015-01-01",
        end:         str                 = "2024-12-31",
        validate:    bool                = True,
        sync_to_s3:  bool                = True,
    ) -> None:
        """Download, validate, and upsert OHLCV data for the given tickers.

        For each ticker the downloaded slice is validated independently
        before being written to DuckDB.  This means a single bad ticker
        does not block the others — it raises immediately with a clear
        error message that includes the path to the JSON report.

        Parameters
        ----------
        tickers:
            List of Yahoo Finance ticker symbols.  Defaults to
            :data:`DEFAULT_TICKERS` (10-stock basket).
        start:
            Start date string ``YYYY-MM-DD``.
        end:
            End date string ``YYYY-MM-DD``.
        validate:
            If ``True`` (default), run :class:`OHLCVValidator` after
            each download and raise :class:`DataValidationError` on
            failure.  Set to ``False`` to skip validation entirely.

        Raises
        ------
        DataValidationError
            When ``validate=True`` and any ticker fails one or more
            data-quality checks.  The exception message includes the
            report path; ``exc.report`` holds the full
            :class:`~alpha_pipeline.validate.ValidationReport`.
        """
        tickers = [t.upper() for t in (tickers or DEFAULT_TICKERS)]
        logger.info("Ingesting %d tickers from %s to %s", len(tickers), start, end)
        _auto_sync = sync_to_s3  # capture before long download

        raw: pd.DataFrame = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=False,
            progress=True,
            threads=True,
        )

        if raw.empty:
            logger.warning("yfinance returned empty DataFrame — check tickers/dates.")
            return

        if isinstance(raw.columns, pd.MultiIndex):
            frames = []
            for ticker in tickers:
                try:
                    sub = raw.xs(ticker, axis=1, level=1).copy()
                except KeyError:
                    logger.warning("Ticker %s not found in downloaded data.", ticker)
                    continue
                sub = sub.rename(columns=str.lower)
                sub["ticker"] = ticker
                sub.index.name = "date"
                frames.append(sub.reset_index())
            df = pd.concat(frames, ignore_index=True)
        else:
            df = raw.copy()
            df = df.rename(columns=str.lower)
            df["ticker"] = tickers[0]
            df.index.name = "date"
            df = df.reset_index()

        df = self._normalise(df)

        # ── Per-ticker validation ─────────────────────────────────────────────
        if validate:
            for ticker in df["ticker"].unique():
                ticker_df = (
                    df[df["ticker"] == ticker]
                    .drop(columns=["ticker"])
                    .set_index("date")
                )
                ticker_df.index = pd.to_datetime(ticker_df.index)
                report = self._validator.validate(ticker_df, ticker)

                if not report.overall_passed:
                    failed = [
                        name for name, c in report.checks.items() if not c.passed
                    ]
                    raise DataValidationError(
                        f"Data validation FAILED for {ticker}  "
                        f"(failed checks: {', '.join(failed)})  "
                        f"— full report: {report.report_path}",
                        report=report,
                    )
                logger.info("Validation PASSED for %s — report: %s",
                            ticker, report.report_path)

        self._upsert(df)
        logger.info("Upserted %d rows into ohlcv.", len(df))

        # ── Auto-sync to S3 after every successful ingest ─────────────────────
        if _auto_sync:
            try:
                s3_key, size_mb, ts = self.sync_duckdb_to_s3()
                logger.info(
                    "DuckDB synced to S3: key=%s  size=%.2f MB  timestamp=%s",
                    s3_key, size_mb, ts,
                )
            except Exception as exc:
                # Non-fatal — local ingest succeeded, S3 sync is best-effort
                logger.warning("S3 sync skipped (non-fatal): %s", exc)

    def load(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load OHLCV rows for a single ticker from DuckDB.

        Parameters
        ----------
        ticker : Ticker symbol (e.g. ``"AAPL"``).
        start  : Optional start date filter ``YYYY-MM-DD``.
        end    : Optional end date filter ``YYYY-MM-DD``.

        Returns
        -------
        pd.DataFrame indexed by ``date``.
        """
        conditions = ["ticker = ?"]
        params: list = [ticker.upper()]
        if start:
            conditions.append("date >= ?")
            params.append(start)
        if end:
            conditions.append("date <= ?")
            params.append(end)

        where = " AND ".join(conditions)
        sql   = f"SELECT * FROM ohlcv WHERE {where} ORDER BY date"
        df    = self._con.execute(sql, params).df()
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").drop(columns=["ticker"])

    def available_tickers(self) -> List[str]:
        """Return tickers currently stored in the database."""
        rows = self._con.execute(
            "SELECT DISTINCT ticker FROM ohlcv ORDER BY ticker"
        ).fetchall()
        return [r[0] for r in rows]

    def sync_duckdb_to_s3(
        self,
        bucket: Optional[str] = None,
        key:    Optional[str] = None,
    ) -> Tuple[str, float, str]:
        """Upload ``prices.duckdb`` to S3 so Lambda can download it at runtime.

        The bucket and key default to the ``DUCKDB_S3_BUCKET`` /
        ``DUCKDB_S3_KEY`` environment variables, falling back to
        ``alpha-pipeline-duckdb`` / ``data/prices.duckdb``.

        The DuckDB connection is checkpointed before upload so the on-disk
        file is fully flushed (WAL merged) before boto3 reads it.

        Parameters
        ----------
        bucket:
            S3 bucket name.  Defaults to the ``DUCKDB_S3_BUCKET`` env var
            or ``alpha-pipeline-duckdb``.
        key:
            S3 object key.  Defaults to the ``DUCKDB_S3_KEY`` env var
            or ``data/prices.duckdb``.

        Returns
        -------
        tuple[str, float, str]
            ``(s3_key, size_mb, iso_timestamp)`` — the S3 key the file was
            written to, the file size in MB, and the UTC upload timestamp.

        Raises
        ------
        ImportError
            If ``boto3`` is not installed.
        botocore.exceptions.ClientError
            On any S3 API error (permissions, bucket not found, etc.).
        FileNotFoundError
            If the DuckDB file does not exist on disk yet.
        """
        try:
            import boto3  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "boto3 is required for S3 sync.  "
                "Install it with:  pip install boto3"
            ) from exc

        bucket = bucket or os.environ.get("DUCKDB_S3_BUCKET", _S3_BUCKET_DEFAULT)
        key    = key    or os.environ.get("DUCKDB_S3_KEY",    _S3_KEY_DEFAULT)

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB file not found at {self.db_path}.  "
                "Run ingest() first to create it."
            )

        # Checkpoint: flush WAL so the on-disk file is consistent
        try:
            self._con.execute("CHECKPOINT")
        except Exception as exc:
            logger.debug("CHECKPOINT skipped: %s", exc)

        size_bytes = self.db_path.stat().st_size
        size_mb    = size_bytes / (1024 * 1024)
        ts         = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Uploading %s → s3://%s/%s  (%.2f MB) …",
            self.db_path, bucket, key, size_mb,
        )

        s3_client = boto3.client("s3")
        s3_client.upload_file(
            Filename  = str(self.db_path),
            Bucket    = bucket,
            Key       = key,
            ExtraArgs = {"Metadata": {"uploaded_at": ts, "size_bytes": str(size_bytes)}},
        )

        logger.info("S3 sync complete: s3://%s/%s  %.2f MB  %s", bucket, key, size_mb, ts)
        return key, size_mb, ts

    def close(self) -> None:
        """Close the DuckDB connection."""
        self._con.close()

    @staticmethod
    def _normalise(df: pd.DataFrame) -> pd.DataFrame:
        col_map = {"adj close": "adj_close", "Adj Close": "adj_close"}
        df = df.rename(columns=col_map)
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"]
        df["date"]   = pd.to_datetime(df["date"]).dt.date
        df["volume"] = df["volume"].fillna(0).astype("int64")
        for col in ["open", "high", "low", "close", "adj_close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]

    def _upsert(self, df: pd.DataFrame) -> None:
        self._con.register("staging", df)
        self._con.execute("""
            INSERT OR REPLACE INTO ohlcv
            SELECT ticker, date, open, high, low, close, adj_close, volume
            FROM staging
        """)
        self._con.unregister("staging")

    def __enter__(self) -> "Ingester":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
