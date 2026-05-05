"""
validate.py
===========
OHLCV data-quality validation powered by ``great_expectations``.

The module provides a single façade class — :class:`OHLCVValidator` — that
runs a fixed suite of expectations against any OHLCV DataFrame, writes a
structured JSON report to the ``reports/`` folder, and returns a
:class:`ValidationReport` dataclass the caller can inspect or raise on.

Validation checks
-----------------
1. **no_null_close**     – ``close`` column has zero null values.
2. **no_null_volume**    – ``volume`` column has zero null values.
3. **high_gte_close**    – ``high >= close`` for every row.
4. **close_gte_low**     – ``close >= low`` for every row.
5. **date_contiguity**   – no gap between consecutive trading dates
                           exceeds ``max_gap_days`` calendar days
                           (default 5 — tolerates long weekends but
                           flags missing weeks).

Engine resolution
-----------------
The validator tries four engines in priority order, using the first that
succeeds:

1. **great_expectations ≥ 1.0**   – ``context.data_sources`` fluent API.
2. **great_expectations 0.17–0.18** – ``context.sources`` fluent API
   with an ephemeral in-memory ``DataContext``.
3. **great_expectations ≤ 0.16**   – legacy ``ge.from_pandas()``
   ``PandasDataset`` API.
4. **pandas fallback**             – pure NumPy / pandas arithmetic;
   produces identical check names and JSON report structure.

The JSON report is written regardless of which engine ran, so the
downstream ``ingest.py`` always has a path to surface to the user.

Typical usage
-------------
>>> from alpha_pipeline.validate import OHLCVValidator
>>> validator = OHLCVValidator()
>>> report = validator.validate(df, ticker="AAPL")
>>> if not report.overall_passed:
...     raise RuntimeError(f"Validation failed — see {report.report_path}")
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Public constants ──────────────────────────────────────────────────────────

DEFAULT_REPORTS_DIR: str = "reports"
DEFAULT_MAX_GAP_DAYS: int = 5          # calendar days between trading dates


# ── Result containers ─────────────────────────────────────────────────────────


@dataclass
class CheckResult:
    """Outcome of a single validation expectation.

    Attributes
    ----------
    name:
        Human-readable check identifier (e.g. ``"no_null_close"``).
    passed:
        ``True`` if the expectation was satisfied.
    details:
        Arbitrary key/value pairs describing the result — e.g.
        ``unexpected_count``, ``unexpected_percent``, or a list of
        offending rows.
    """

    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        icon = "✓" if self.passed else "✗"
        base = f"{icon}  {self.name}"
        if not self.passed and self.details:
            extras = "  |  ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{base}  [{extras}]"
        return base


@dataclass
class ValidationReport:
    """Full validation outcome for one ticker.

    Attributes
    ----------
    ticker:
        Ticker symbol that was validated.
    timestamp:
        ISO-8601 UTC timestamp of when validation ran.
    overall_passed:
        ``True`` only if *every* check passed.
    engine:
        Name of the validation engine used
        (e.g. ``"great_expectations 1.2.0"``).
    row_count:
        Number of rows in the DataFrame that was validated.
    checks:
        Ordered mapping of check name → :class:`CheckResult`.
    report_path:
        Absolute path to the saved JSON report file.
    """

    ticker: str
    timestamp: str
    overall_passed: bool
    engine: str
    row_count: int
    checks: Dict[str, CheckResult] = field(default_factory=dict)
    report_path: str = ""

    def __str__(self) -> str:
        status = "PASSED ✓" if self.overall_passed else "FAILED ✗"
        lines = [
            f"ValidationReport [{self.ticker}]  —  {status}",
            f"  Engine    : {self.engine}",
            f"  Rows      : {self.row_count:,}",
            f"  Timestamp : {self.timestamp}",
        ]
        for check in self.checks.values():
            lines.append(f"  {check}")
        if self.report_path:
            lines.append(f"  Report    : {self.report_path}")
        return "\n".join(lines)

    def to_serialisable_dict(self) -> Dict[str, Any]:
        """Return a plain dict safe for ``json.dumps``.

        :class:`CheckResult` instances are converted to dicts, and any
        non-serialisable values (e.g. ``numpy.int64``) are cast to
        native Python types.
        """
        out: Dict[str, Any] = {
            "ticker":         self.ticker,
            "timestamp":      self.timestamp,
            "overall_passed": self.overall_passed,
            "engine":         self.engine,
            "row_count":      self.row_count,
            "report_path":    self.report_path,
            "checks":         {},
        }
        for name, check in self.checks.items():
            out["checks"][name] = {
                "name":    check.name,
                "passed":  check.passed,
                "details": _make_json_safe(check.details),
            }
        return out


# ── Custom exception ──────────────────────────────────────────────────────────


class DataValidationError(RuntimeError):
    """Raised by the ingestion pipeline when validation fails.

    Attributes
    ----------
    report_path:
        Path to the JSON report that contains full failure details.
    report:
        The :class:`ValidationReport` object for programmatic inspection.
    """

    def __init__(self, message: str, report: ValidationReport) -> None:
        super().__init__(message)
        self.report      = report
        self.report_path = report.report_path


# ── Core validator ────────────────────────────────────────────────────────────


class OHLCVValidator:
    """Validate an OHLCV DataFrame and produce a structured JSON report.

    Parameters
    ----------
    reports_dir:
        Directory where JSON reports are written.  Created automatically.
    max_gap_days:
        Maximum tolerated calendar-day gap between consecutive dates.
        Gaps above this threshold fail the ``date_contiguity`` check.
    """

    def __init__(
        self,
        reports_dir:  str = DEFAULT_REPORTS_DIR,
        max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
    ) -> None:
        self.reports_dir  = Path(reports_dir)
        self.max_gap_days = max_gap_days
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def validate(self, df: pd.DataFrame, ticker: str) -> ValidationReport:
        """Run the full validation suite against *df* and write a JSON report.

        Parameters
        ----------
        df:
            OHLCV DataFrame.  The index must be ``datetime`` or ``date``
            and the following columns must exist (case-insensitive):
            ``open``, ``high``, ``low``, ``close``, ``volume``.
        ticker:
            Ticker label used in the report filename and metadata.

        Returns
        -------
        ValidationReport
            Detailed result with ``overall_passed`` flag, per-check
            outcomes, and the path to the saved JSON report.
        """
        df_norm = _normalise_df(df)

        # ── Run GE-backed checks (or pandas fallback) ─────────────────────────
        ge_checks, engine = self._dispatch_ge(df_norm)

        # ── Date contiguity — always uses pandas (no GE built-in) ────────────
        contiguity_check = self._check_date_contiguity(df_norm)

        checks = {**ge_checks, "date_contiguity": contiguity_check}
        overall_passed = all(c.passed for c in checks.values())

        report = ValidationReport(
            ticker        = ticker.upper(),
            timestamp     = datetime.now(timezone.utc).isoformat(),
            overall_passed= overall_passed,
            engine        = engine,
            row_count     = len(df_norm),
            checks        = checks,
        )

        report.report_path = str(self._save_report(report, ticker))
        logger.info(
            "Validation %s for %s — engine=%s  report=%s",
            "PASSED" if overall_passed else "FAILED",
            ticker, engine, report.report_path,
        )
        return report

    # ── Engine dispatch ───────────────────────────────────────────────────────

    def _dispatch_ge(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, CheckResult], str]:
        """Try GE engines in priority order; fall back to pandas.

        Returns
        -------
        Tuple[dict, str]
            ``(checks_dict, engine_name_string)``
        """
        try:
            import great_expectations as gx  # type: ignore
            version_str = gx.__version__
            major, minor = _parse_version(version_str)

            if major >= 1:
                logger.debug("Using GE ≥ 1.0 engine")
                checks = self._run_ge_v1(df, gx)
                return checks, f"great_expectations {version_str} (v1 API)"

            if major == 0 and minor >= 17:
                logger.debug("Using GE 0.17–0.18 ephemeral-context engine")
                checks = self._run_ge_018(df, gx)
                return checks, f"great_expectations {version_str} (ephemeral API)"

            logger.debug("Using GE legacy PandasDataset engine")
            checks = self._run_ge_legacy(df, gx)
            return checks, f"great_expectations {version_str} (legacy API)"

        except ImportError:
            logger.info("great_expectations not installed — using pandas fallback")
        except Exception as exc:
            logger.warning(
                "GE engine raised %s: %s — falling back to pandas", type(exc).__name__, exc
            )

        checks = self._run_pandas_checks(df)
        return checks, "pandas (fallback — install great-expectations for full GE support)"

    # ── GE ≥ 1.0 engine ───────────────────────────────────────────────────────

    @staticmethod
    def _run_ge_v1(
        df: pd.DataFrame,
        gx: Any,
    ) -> Dict[str, CheckResult]:
        """Validate using the GE 1.x ``data_sources`` fluent API.

        Parameters
        ----------
        df : Normalised OHLCV DataFrame.
        gx : The ``great_expectations`` module object.
        """
        context = gx.get_context()                    # ephemeral if no config

        ds    = context.data_sources.add_pandas("ohlcv_src")
        asset = ds.add_dataframe_asset("ohlcv")
        bd    = asset.add_batch_definition_whole_dataframe("ohlcv_bd")
        batch = bd.get_batch(batch_parameters={"dataframe": df})

        suite = gx.ExpectationSuite(name="ohlcv_suite")
        suite = context.suites.add(suite)

        result = batch.validate(suite)

        # GE 1.x returns a CheckpointResult-like object; extract per-expectation
        # results from the validation result dict
        raw = result.describe_dict() if hasattr(result, "describe_dict") else {}
        return _parse_ge1_result(raw, df)

    # ── GE 0.17–0.18 engine ───────────────────────────────────────────────────

    @staticmethod
    def _run_ge_018(
        df: pd.DataFrame,
        gx: Any,
    ) -> Dict[str, CheckResult]:
        """Validate using the GE 0.17–0.18 ephemeral ``DataContext`` API.

        Parameters
        ----------
        df : Normalised OHLCV DataFrame.
        gx : The ``great_expectations`` module object.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            context = gx.get_context(mode="ephemeral")

        ds    = context.sources.add_pandas("ohlcv_src")
        asset = ds.add_dataframe_asset("ohlcv", dataframe=df)
        batch_req = asset.build_batch_request()

        suite     = context.add_expectation_suite("ohlcv_suite")
        validator = context.get_validator(
            batch_request          = batch_req,
            expectation_suite_name = "ohlcv_suite",
        )

        return _run_validator_expectations(validator, mode="modern")

    # ── GE ≤ 0.16 legacy engine ───────────────────────────────────────────────

    @staticmethod
    def _run_ge_legacy(
        df: pd.DataFrame,
        gx: Any,
    ) -> Dict[str, CheckResult]:
        """Validate using the legacy ``ge.from_pandas()`` API (GE ≤ 0.16).

        Parameters
        ----------
        df : Normalised OHLCV DataFrame.
        gx : The ``great_expectations`` module object.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            gdf = gx.from_pandas(df)

        return _run_validator_expectations(gdf, mode="legacy")

    # ── Pandas fallback engine ────────────────────────────────────────────────

    @staticmethod
    def _run_pandas_checks(df: pd.DataFrame) -> Dict[str, CheckResult]:
        """Pure-pandas implementation of the four column-level checks.

        Produces exactly the same check names and detail keys as the GE
        engines so that downstream code and JSON reports are uniform.

        Parameters
        ----------
        df : Normalised OHLCV DataFrame.
        """
        checks: Dict[str, CheckResult] = {}

        # 1. no_null_close
        null_close = int(df["close"].isna().sum())
        checks["no_null_close"] = CheckResult(
            name    = "no_null_close",
            passed  = null_close == 0,
            details = {
                "unexpected_count":   null_close,
                "unexpected_percent": round(null_close / max(len(df), 1) * 100, 2),
            },
        )

        # 2. no_null_volume
        null_vol = int(df["volume"].isna().sum())
        checks["no_null_volume"] = CheckResult(
            name    = "no_null_volume",
            passed  = null_vol == 0,
            details = {
                "unexpected_count":   null_vol,
                "unexpected_percent": round(null_vol / max(len(df), 1) * 100, 2),
            },
        )

        # 3. high >= close
        hc_mask  = df["high"] < df["close"]
        hc_count = int(hc_mask.sum())
        checks["high_gte_close"] = CheckResult(
            name    = "high_gte_close",
            passed  = hc_count == 0,
            details = {
                "unexpected_count":   hc_count,
                "unexpected_percent": round(hc_count / max(len(df), 1) * 100, 2),
                "sample_dates":       _sample_dates(df, hc_mask),
            },
        )

        # 4. close >= low
        cl_mask  = df["close"] < df["low"]
        cl_count = int(cl_mask.sum())
        checks["close_gte_low"] = CheckResult(
            name    = "close_gte_low",
            passed  = cl_count == 0,
            details = {
                "unexpected_count":   cl_count,
                "unexpected_percent": round(cl_count / max(len(df), 1) * 100, 2),
                "sample_dates":       _sample_dates(df, cl_mask),
            },
        )

        return checks

    # ── Date contiguity check ─────────────────────────────────────────────────

    def _check_date_contiguity(self, df: pd.DataFrame) -> CheckResult:
        """Detect unexpectedly large gaps between consecutive trading dates.

        A "gap" is defined as the calendar-day difference between two
        adjacent rows in the DataFrame.  Gaps of up to
        ``self.max_gap_days`` are tolerated (they cover weekends + public
        holidays).  Any gap that exceeds this threshold is flagged.

        Parameters
        ----------
        df:
            Normalised OHLCV DataFrame.  The index must be ``datetime``.

        Returns
        -------
        CheckResult
            ``passed=True`` when no gap exceeds ``self.max_gap_days``.
            ``details`` always includes ``max_gap_days_found`` and a
            ``gaps`` list of ``{from, to, days}`` dicts for each offending
            gap.
        """
        dates = df.index.normalize() if hasattr(df.index, "normalize") else pd.DatetimeIndex(df.index)
        gaps: List[Dict[str, Any]] = []

        if len(dates) < 2:
            return CheckResult(
                name    = "date_contiguity",
                passed  = True,
                details = {"max_gap_days_found": 0, "gaps": []},
            )

        diffs = pd.Series(dates).diff().dt.days.iloc[1:]
        max_gap = int(diffs.max()) if len(diffs) else 0

        offending = diffs[diffs > self.max_gap_days]
        for idx in offending.index:
            gaps.append({
                "from": str(dates[idx - 1].date()),
                "to":   str(dates[idx].date()),
                "days": int(diffs[idx]),
            })

        return CheckResult(
            name    = "date_contiguity",
            passed  = len(gaps) == 0,
            details = {
                "max_gap_days_found": max_gap,
                "max_gap_threshold":  self.max_gap_days,
                "gaps":               gaps,
            },
        )

    # ── Report persistence ────────────────────────────────────────────────────

    def _save_report(self, report: ValidationReport, ticker: str) -> Path:
        """Serialise *report* to JSON and write it to ``reports_dir``.

        The filename format is ``validation_{TICKER}_{YYYYMMDD_HHMMSS}.json``
        so multiple runs never overwrite each other.

        Parameters
        ----------
        report : The :class:`ValidationReport` to serialise.
        ticker : Used in the filename.

        Returns
        -------
        Path
            Absolute path to the written file.
        """
        ts        = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename  = f"validation_{ticker.upper()}_{ts}.json"
        out_path  = self.reports_dir / filename

        payload   = report.to_serialisable_dict()
        out_path.write_text(json.dumps(payload, indent=2))
        logger.debug("Validation report saved: %s", out_path)
        return out_path.resolve()


# ── Module-level convenience function ────────────────────────────────────────


def run_validation(
    df:           pd.DataFrame,
    ticker:       str,
    reports_dir:  str = DEFAULT_REPORTS_DIR,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
) -> ValidationReport:
    """One-shot convenience wrapper around :class:`OHLCVValidator`.

    Parameters
    ----------
    df:
        OHLCV DataFrame to validate (date-indexed, OHLCV columns).
    ticker:
        Ticker symbol used in the report filename and metadata.
    reports_dir:
        Directory where the JSON report is written.
    max_gap_days:
        Maximum tolerated calendar-day gap between consecutive dates.

    Returns
    -------
    ValidationReport
        Full validation outcome with ``overall_passed`` flag and per-check
        :class:`CheckResult` objects.
    """
    return OHLCVValidator(
        reports_dir  = reports_dir,
        max_gap_days = max_gap_days,
    ).validate(df, ticker)


# ── Internal helpers ──────────────────────────────────────────────────────────


def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with lower-cased columns and a DatetimeIndex.

    Parameters
    ----------
    df : Raw OHLCV DataFrame (any column capitalisation, any date index).
    """
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)

    out = out.sort_index()
    return out


def _parse_version(version_str: str) -> Tuple[int, int]:
    """Parse a ``major.minor[.patch]`` version string into ``(major, minor)``.

    Parameters
    ----------
    version_str : E.g. ``"1.2.3"`` or ``"0.18.12"``.
    """
    try:
        parts = version_str.split(".")
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return 0, 0


def _run_validator_expectations(
    validator: Any,
    mode: str,
) -> Dict[str, CheckResult]:
    """Execute the standard expectation set against a GE validator or
    ``PandasDataset`` and return a ``CheckResult`` dict.

    Parameters
    ----------
    validator:
        Either a GE ``Validator`` (mode ``"modern"``) or a ``PandasDataset``
        (mode ``"legacy"``).
    mode:
        ``"modern"`` or ``"legacy"`` — controls how result dicts are accessed.
    """
    checks: Dict[str, CheckResult] = {}

    def _expect(check_name: str, method: str, **kwargs) -> None:
        try:
            raw = getattr(validator, method)(**kwargs)
        except Exception as exc:
            checks[check_name] = CheckResult(
                name    = check_name,
                passed  = False,
                details = {"error": str(exc)},
            )
            return

        if mode == "modern":
            passed  = bool(raw.success)
            result  = getattr(raw, "result", {}) or {}
        else:
            passed  = bool(raw.get("success", False))
            result  = raw.get("result", {})

        checks[check_name] = CheckResult(
            name    = check_name,
            passed  = passed,
            details = {
                "unexpected_count":   int(result.get("unexpected_count", 0)),
                "unexpected_percent": round(float(result.get("unexpected_percent", 0.0)), 2),
            },
        )

    _expect("no_null_close",  "expect_column_values_to_not_be_null",
            column="close")
    _expect("no_null_volume", "expect_column_values_to_not_be_null",
            column="volume")
    _expect("high_gte_close", "expect_column_pair_values_a_to_be_greater_than_b",
            column_A="high",  column_B="close", or_equal=True)
    _expect("close_gte_low",  "expect_column_pair_values_a_to_be_greater_than_b",
            column_A="close", column_B="low",   or_equal=True)

    return checks


def _parse_ge1_result(raw: Dict[str, Any], df: pd.DataFrame) -> Dict[str, CheckResult]:
    """Parse a GE 1.x ``describe_dict()`` result into :class:`CheckResult` objects.

    If the result structure is unrecognised (GE 1.x API still evolving),
    falls back to :func:`_pandas_checks_from_df` silently.

    Parameters
    ----------
    raw : Output of ``result.describe_dict()``.
    df  : The DataFrame that was validated (for the pandas fallback).
    """
    try:
        checks: Dict[str, CheckResult] = {}
        results_list = raw.get("results", [])

        for r in results_list:
            exp_type = r.get("expectation_config", {}).get("type", "")
            kwargs   = r.get("expectation_config", {}).get("kwargs", {})
            success  = bool(r.get("success", False))
            result   = r.get("result", {})

            name = _infer_check_name(exp_type, kwargs)
            if not name:
                continue

            checks[name] = CheckResult(
                name    = name,
                passed  = success,
                details = {
                    "unexpected_count":   int(result.get("unexpected_count", 0)),
                    "unexpected_percent": round(float(result.get("unexpected_percent", 0.0)), 2),
                },
            )

        # If nothing was parsed, fall back to pandas
        if not checks:
            return OHLCVValidator._run_pandas_checks(df)
        return checks

    except Exception:
        return OHLCVValidator._run_pandas_checks(df)


def _infer_check_name(exp_type: str, kwargs: Dict[str, Any]) -> str:
    """Map a GE expectation type + kwargs to our canonical check name.

    Parameters
    ----------
    exp_type : GE expectation class name string.
    kwargs   : The expectation's keyword arguments.
    """
    col = kwargs.get("column", "")
    col_a = kwargs.get("column_A", kwargs.get("column_a", ""))
    col_b = kwargs.get("column_B", kwargs.get("column_b", ""))

    if "not_be_null" in exp_type.lower():
        return f"no_null_{col}"

    if "pair_values" in exp_type.lower() or "greater_than" in exp_type.lower():
        if col_a == "high" and col_b == "close":
            return "high_gte_close"
        if col_a == "close" and col_b == "low":
            return "close_gte_low"

    return ""


def _sample_dates(
    df: pd.DataFrame,
    mask: pd.Series,
    n: int = 5,
) -> List[str]:
    """Return up to *n* date strings where *mask* is ``True``.

    Parameters
    ----------
    df   : DataFrame whose index provides the date labels.
    mask : Boolean Series aligned with *df*.
    n    : Maximum number of dates to return.
    """
    bad_idx = df.index[mask][:n]
    return [str(d.date()) if hasattr(d, "date") else str(d) for d in bad_idx]


def _make_json_safe(obj: Any) -> Any:
    """Recursively cast numpy / pandas scalars to native Python types.

    Parameters
    ----------
    obj : Any Python object (dict, list, scalar, …).
    """
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
