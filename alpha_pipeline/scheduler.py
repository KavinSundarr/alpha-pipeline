"""
scheduler.py
============
APScheduler-based pipeline scheduler.

Runs the full ingest → features refresh cycle for all configured tickers
every weekday at 18:00 UTC using a cron trigger.  Every execution is
logged to ``logs/pipeline.log`` via a rotating file handler (10 MB cap,
5 backups) and a Rich summary panel is printed to the terminal at the
end of each run.

Typical usage
-------------
Start the scheduler from the CLI::

    python main.py schedule                     # default 10-ticker basket
    python main.py schedule --tickers AAPL,MSFT # custom basket
    python main.py schedule --run-now           # fire immediately, then keep running
    python main.py schedule --hour 9 --minute 30  # custom daily time (UTC)

Or embed it programmatically::

    from alpha_pipeline.scheduler import PipelineScheduler
    sched = PipelineScheduler(tickers=["AAPL", "MSFT"], db_path="data/prices.duckdb")
    sched.start(block=True)
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from alpha_pipeline.ingestion import DEFAULT_TICKERS, Ingester
from alpha_pipeline.features import compute_features

# ── Optional APScheduler import ───────────────────────────────────────────────
try:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    _HAS_APSCHEDULER = True
except ImportError:  # pragma: no cover
    _HAS_APSCHEDULER = False

# ── Constants ─────────────────────────────────────────────────────────────────

_LOG_FORMAT    = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
_LOG_DATEFMT   = "%Y-%m-%d %H:%M:%S"
_MAX_LOG_BYTES = 10 * 1024 * 1024   # 10 MB per file
_BACKUP_COUNT  = 5
_DEFAULT_LOG_DIR = "logs"
_DEFAULT_DB      = "data/prices.duckdb"

console = Console()
logger  = logging.getLogger("alpha_pipeline.scheduler")


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class RunResult:
    """Outcome of a single scheduled pipeline run.

    Attributes
    ----------
    run_id:
        Monotonically increasing integer for this process lifetime.
    started_at:
        UTC datetime when the run began.
    finished_at:
        UTC datetime when the run ended (or errored).
    tickers_requested:
        Full list of tickers attempted.
    tickers_updated:
        Tickers for which ingest + features completed successfully.
    rows_inserted:
        Total OHLCV rows upserted across all tickers.
    feature_rows:
        Total feature rows computed across all tickers.
    errors:
        Mapping of ``ticker → error message`` for any failure.
    elapsed_seconds:
        Wall-clock duration of the run.
    """
    run_id:             int
    started_at:         datetime
    finished_at:        Optional[datetime]              = None
    tickers_requested:  List[str]                       = field(default_factory=list)
    tickers_updated:    List[str]                       = field(default_factory=list)
    rows_inserted:      int                             = 0
    feature_rows:       int                             = 0
    errors:             Dict[str, str]                  = field(default_factory=dict)
    elapsed_seconds:    float                           = 0.0

    @property
    def succeeded(self) -> bool:
        return len(self.errors) == 0

    @property
    def duration_str(self) -> str:
        s = self.elapsed_seconds
        if s < 60:
            return f"{s:.1f}s"
        m, s2 = divmod(int(s), 60)
        return f"{m}m {s2}s"


# ── Core scheduler class ──────────────────────────────────────────────────────

class PipelineScheduler:
    """Weekday 18:00 UTC cron scheduler for the alpha-pipeline.

    Parameters
    ----------
    tickers:
        Tickers to refresh.  Defaults to :data:`~alpha_pipeline.ingestion.DEFAULT_TICKERS`.
    db_path:
        Path to DuckDB file.
    log_dir:
        Directory where ``pipeline.log`` is written.
    hour:
        UTC hour of the daily cron trigger (default 18).
    minute:
        UTC minute of the daily cron trigger (default 0).
    ingest_start:
        Start date passed to :meth:`~alpha_pipeline.ingestion.Ingester.ingest`
        on each run.  Defaults to ``"2015-01-01"`` — this means the upsert is
        idempotent; existing rows are overwritten, new rows are inserted.
    ingest_end:
        End date for each ingest run.  ``None`` means "today".
    background:
        If ``True``, use a background (non-blocking) scheduler thread.
        If ``False`` (default), block the calling thread.
    """

    def __init__(
        self,
        tickers:       Optional[List[str]] = None,
        db_path:       str                 = _DEFAULT_DB,
        log_dir:       str                 = _DEFAULT_LOG_DIR,
        hour:          int                 = 18,
        minute:        int                 = 0,
        ingest_start:  str                 = "2015-01-01",
        ingest_end:    Optional[str]       = None,
        background:    bool                = False,
    ) -> None:
        self.tickers      = [t.upper() for t in (tickers or DEFAULT_TICKERS)]
        self.db_path      = db_path
        self.log_dir      = Path(log_dir)
        self.hour         = hour
        self.minute       = minute
        self.ingest_start = ingest_start
        self.ingest_end   = ingest_end
        self.background   = background

        self._run_counter = 0
        self._scheduler   = None  # created lazily in start()

        self._setup_logging()

    # ── Logging ───────────────────────────────────────────────────────────────

    def _setup_logging(self) -> None:
        """Configure root logger + rotating file handler.

        The log directory and ``pipeline.log`` file are always created.
        If the root logger has already been configured by the CLI's
        ``_setup_logging()`` call, we skip adding a second stream handler
        but still ensure the rotating file handler is attached.
        """
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / "pipeline.log"

        root = logging.getLogger()

        if not root.handlers:
            # Fresh logger — add a minimal console handler
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setLevel(logging.WARNING)
            stream_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _LOG_DATEFMT))
            root.setLevel(logging.DEBUG)
            root.addHandler(stream_handler)

        # Add rotating file handler for *this specific log_path* if not present
        self._attach_file_handler(root, log_path)
        logger.info("Logging initialised → %s", log_path)

    def _ensure_file_handler(self) -> None:
        """Guarantee the rotating file handler for *this* log path is present.

        Safe to call multiple times — attaches at most one handler per path.
        Called automatically in :meth:`start` so that the handler is present
        even when the root logger was pre-configured by the CLI before this
        object was created.
        """
        log_path = self.log_dir / "pipeline.log"
        self._attach_file_handler(logging.getLogger(), log_path)
        logger.info("File handler ensured → %s", log_path)

    @staticmethod
    def _attach_file_handler(root: logging.Logger, log_path: Path) -> None:
        """Attach a :class:`~logging.handlers.RotatingFileHandler` for
        *log_path* to *root* only if no handler already targets that path."""
        resolved = str(log_path.resolve())
        already = any(
            isinstance(h, logging.handlers.RotatingFileHandler)
            and Path(getattr(h, "baseFilename", "")).resolve() == Path(resolved)
            for h in root.handlers
        )
        if already:
            return
        fh = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes    = _MAX_LOG_BYTES,
            backupCount = _BACKUP_COUNT,
            encoding    = "utf-8",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(_LOG_FORMAT, _LOG_DATEFMT))
        root.addHandler(fh)

    # ── Pipeline job ──────────────────────────────────────────────────────────

    def _run_pipeline(self) -> RunResult:
        """Execute one full ingest → features cycle.

        This is the function APScheduler calls.  All exceptions are caught
        per-ticker so a single bad ticker does not abort the whole run.

        Returns
        -------
        RunResult
            Populated result object (also logged to ``pipeline.log``).
        """
        self._run_counter += 1
        run_id    = self._run_counter
        t0        = time.monotonic()
        started   = datetime.now(tz=timezone.utc)
        end_date  = self.ingest_end or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

        result = RunResult(
            run_id            = run_id,
            started_at        = started,
            tickers_requested = list(self.tickers),
        )

        logger.info(
            "=== Pipeline run #%d START  tickers=%s  window=%s→%s ===",
            run_id, self.tickers, self.ingest_start, end_date,
        )

        # ── Step 1: Ingest ────────────────────────────────────────────────────
        try:
            with Ingester(db_path=self.db_path) as ing:
                rows_before = ing._con.execute(
                    "SELECT COUNT(*) FROM ohlcv"
                ).fetchone()[0]

                ing.ingest(
                    tickers  = self.tickers,
                    start    = self.ingest_start,
                    end      = end_date,
                    validate = False,   # validation can run standalone; skip here for speed
                )

                rows_after = ing._con.execute(
                    "SELECT COUNT(*) FROM ohlcv"
                ).fetchone()[0]
                result.rows_inserted = rows_after - rows_before

                # ── Step 2: Features ──────────────────────────────────────────
                for ticker in self.tickers:
                    try:
                        price_df = ing.load(ticker)
                        if price_df.empty:
                            logger.warning("run #%d: %s — no price data, skipping features", run_id, ticker)
                            continue
                        feat_df = compute_features(price_df)
                        result.feature_rows += len(feat_df.dropna())
                        result.tickers_updated.append(ticker)
                        logger.debug("run #%d: %s — features OK (%d rows)", run_id, ticker, len(feat_df))
                    except Exception as exc:  # noqa: BLE001
                        msg = f"{type(exc).__name__}: {exc}"
                        result.errors[ticker] = msg
                        logger.error("run #%d: %s features FAILED — %s", run_id, ticker, msg)

        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            result.errors["__ingest__"] = msg
            logger.error("run #%d: ingest FAILED — %s", run_id, msg)

        result.finished_at     = datetime.now(tz=timezone.utc)
        result.elapsed_seconds = time.monotonic() - t0

        status_str = "SUCCESS" if result.succeeded else f"PARTIAL ({len(result.errors)} errors)"
        logger.info(
            "=== Pipeline run #%d END  status=%s  tickers_ok=%d  rows_inserted=%d  "
            "feature_rows=%d  elapsed=%.1fs ===",
            run_id,
            status_str,
            len(result.tickers_updated),
            result.rows_inserted,
            result.feature_rows,
            result.elapsed_seconds,
        )

        self._print_summary(result)
        return result

    # ── Rich terminal summary ─────────────────────────────────────────────────

    def _print_summary(self, r: RunResult) -> None:
        """Render a Rich panel summary to the terminal."""
        ok_colour = "bold green" if r.succeeded else "bold yellow"
        status    = "✓ SUCCESS" if r.succeeded else f"⚠ PARTIAL ({len(r.errors)} error{'s' if len(r.errors) != 1 else ''})"

        tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
        tbl.add_column("key",   style="bold cyan",  min_width=22)
        tbl.add_column("value", justify="left")

        tbl.add_row("Run #",            str(r.run_id))
        tbl.add_row("Started (UTC)",    r.started_at.strftime("%Y-%m-%d %H:%M:%S"))
        tbl.add_row("Duration",         r.duration_str)
        tbl.add_row(
            "Tickers updated",
            f"[green]{len(r.tickers_updated)}[/] / [cyan]{len(r.tickers_requested)}[/]  "
            f"[dim]({', '.join(r.tickers_updated) if r.tickers_updated else 'none'})[/]",
        )
        tbl.add_row(
            "Rows inserted",
            f"[green]+{r.rows_inserted:,}[/]" if r.rows_inserted >= 0 else str(r.rows_inserted),
        )
        tbl.add_row(
            "Feature rows",
            f"[cyan]{r.feature_rows:,}[/]",
        )
        tbl.add_row("Log",              str(self.log_dir / "pipeline.log"))

        if r.errors:
            err_lines = "\n".join(
                f"[red]  {tkr}[/]: [dim]{msg}[/]"
                for tkr, msg in r.errors.items()
            )
            tbl.add_row("Errors", err_lines)

        panel = Panel(
            tbl,
            title   = f"[{ok_colour}]Pipeline Run #{r.run_id}  {status}[/]",
            border_style = "green" if r.succeeded else "yellow",
            expand  = False,
        )
        console.print()
        console.print(panel)
        console.print()

    # ── Scheduler lifecycle ───────────────────────────────────────────────────

    def _next_run_display(self) -> str:
        """Return a human-readable string for the next scheduled weekday run.

        APScheduler only populates ``job.next_run_time`` *after* the scheduler
        has started, so we compute it independently from the configured
        ``hour`` / ``minute`` and today's UTC date.
        """
        now = datetime.now(tz=timezone.utc)
        # Find the next Mon–Fri slot at self.hour:self.minute UTC
        candidate = now.replace(
            hour=self.hour, minute=self.minute, second=0, microsecond=0
        )
        # If today's slot is already past, start looking from tomorrow
        if candidate <= now:
            from datetime import timedelta
            candidate += timedelta(days=1)
        # Advance until we land on a weekday (Mon=0 … Fri=4)
        from datetime import timedelta as _td
        for _ in range(7):
            if candidate.weekday() < 5:   # 0–4 are Mon–Fri
                break
            candidate += _td(days=1)
        return candidate.strftime("%Y-%m-%d %H:%M:%S UTC")

    def start(self, block: Optional[bool] = None, run_now: bool = False) -> None:
        """Start APScheduler.

        Parameters
        ----------
        block:
            Override ``self.background``; ``True`` blocks the caller thread.
        run_now:
            If ``True``, execute one pipeline run immediately *before* handing
            off to the scheduler loop.  Useful for a first-boot refresh.
        """
        if not _HAS_APSCHEDULER:
            console.print(
                "\n[bold red]✗ APScheduler not installed.[/]  "
                "Run  [bold yellow]pip install apscheduler>=3.10.0[/]  then retry.\n"
            )
            raise SystemExit(1)

        self._ensure_file_handler()
        blocking = not self.background if block is None else block

        SchedulerCls = BlockingScheduler if blocking else BackgroundScheduler

        self._scheduler = SchedulerCls(timezone="UTC")
        self._scheduler.add_job(
            self._run_pipeline,
            trigger   = CronTrigger(
                day_of_week = "mon-fri",
                hour        = self.hour,
                minute      = self.minute,
                timezone    = "UTC",
            ),
            id        = "pipeline_refresh",
            name      = "OHLCV ingest + features",
            misfire_grace_time = 3600,   # tolerate up to 1h late start
            coalesce  = True,            # run once even if multiple misfires stacked
        )

        # next_run_time is only populated after .start() — compute it ourselves
        next_run_str = self._next_run_display()
        console.print()
        console.print(
            Panel(
                f"[bold cyan]Alpha-Pipeline Scheduler[/]\n\n"
                f"  Tickers  : [yellow]{', '.join(self.tickers)}[/]\n"
                f"  Schedule : [green]Mon–Fri {self.hour:02d}:{self.minute:02d} UTC[/]\n"
                f"  DB       : [dim]{self.db_path}[/]\n"
                f"  Log      : [dim]{self.log_dir / 'pipeline.log'}[/]\n"
                f"  Next run : [bold]{next_run_str}[/]\n\n"
                f"  Press [bold]Ctrl-C[/] to stop.",
                title        = "[bold]Scheduler Started[/]",
                border_style = "cyan",
                expand       = False,
            )
        )
        console.print()

        logger.info(
            "Scheduler started — %s  cron=Mon-Fri %02d:%02d UTC  tickers=%s",
            SchedulerCls.__name__, self.hour, self.minute, self.tickers,
        )

        if run_now:
            console.print("[dim]--run-now flag set — executing pipeline immediately …[/]\n")
            logger.info("run_now=True: firing pipeline immediately before entering scheduler loop")
            self._run_pipeline()

        try:
            self._scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            console.print("\n[bold yellow]Scheduler stopped by user.[/]\n")
            logger.info("Scheduler stopped (KeyboardInterrupt / SystemExit).")

    def stop(self) -> None:
        """Gracefully shut down the scheduler (useful when ``background=True``)."""
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=True)
            logger.info("Scheduler shut down cleanly.")

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "PipelineScheduler":
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


# ── Module-level convenience ──────────────────────────────────────────────────

def run_scheduler(
    tickers:      Optional[List[str]] = None,
    db_path:      str                 = _DEFAULT_DB,
    log_dir:      str                 = _DEFAULT_LOG_DIR,
    hour:         int                 = 18,
    minute:       int                 = 0,
    ingest_start: str                 = "2015-01-01",
    run_now:      bool                = False,
    background:   bool                = False,
) -> PipelineScheduler:
    """Create and start a :class:`PipelineScheduler`.

    This is the function called by the ``python main.py schedule`` CLI command.
    It blocks until Ctrl-C unless ``background=True``.

    Returns
    -------
    PipelineScheduler
        The running scheduler (useful when ``background=True``).
    """
    sched = PipelineScheduler(
        tickers      = tickers,
        db_path      = db_path,
        log_dir      = log_dir,
        hour         = hour,
        minute       = minute,
        ingest_start = ingest_start,
    )
    sched.start(block=not background, run_now=run_now)
    return sched
