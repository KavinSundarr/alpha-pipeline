"""
main.py
=======
CLI entry-point for the alpha-pipeline project (powered by Typer + Rich).

Commands
--------
  ingest     Download OHLCV data via yfinance and persist to DuckDB.
  features   Compute technical features for a ticker and show a preview table.
  backtest   Run the SMA-crossover strategy and print performance metrics.
  run-all    Full pipeline for every ticker; ranked Rich summary table.
  portfolio  Equal-weighted multi-ticker portfolio backtest with Rich output.
  validate   Run data-quality validation on a stored ticker and show results.
  schedule   Start the APScheduler cron daemon (weekday 18:00 UTC refresh).

Examples
--------
  python main.py ingest
  python main.py ingest --tickers AAPL,MSFT,TSLA --start 2020-01-01
  python main.py features --ticker AAPL --start 2020-01-01
  python main.py backtest --ticker AAPL --start 2020-01-01
  python main.py backtest --ticker NVDA --start 2018-01-01 --sma-fast 10 --sma-slow 30
  python main.py run-all --start 2020-01-01
  python main.py portfolio --start 2020-01-01 --end 2024-01-01
  python main.py portfolio --tickers AAPL,MSFT,NVDA --sma-fast 10 --sma-slow 30
  python main.py validate --ticker AAPL
  python main.py validate --ticker AAPL --start 2022-01-01 --max-gap-days 7
  python main.py schedule
  python main.py schedule --tickers AAPL,MSFT,NVDA --run-now
  python main.py schedule --hour 9 --minute 30
"""

from __future__ import annotations

import logging
import sys
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import box

from alpha_pipeline.ingestion  import DEFAULT_TICKERS, Ingester
from alpha_pipeline.features   import compute_features
from alpha_pipeline.backtest   import run_backtest, BacktestResult
from alpha_pipeline.portfolio  import run_portfolio, PortfolioResult
from alpha_pipeline.validate   import (
    DataValidationError,
    OHLCVValidator,
    ValidationReport,
    CheckResult,
)
from alpha_pipeline.scheduler  import run_scheduler

# ── App setup ─────────────────────────────────────────────────────────────────

app = typer.Typer(
    name="alpha-pipeline",
    help="Quant data-engineering pipeline: ingest → features → backtest.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()

_DEFAULT_DB    = "data/prices.duckdb"
_DEFAULT_START = "2015-01-01"
_DEFAULT_END   = __import__("datetime").date.today().strftime("%Y-%m-%d")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


# ── ingest ────────────────────────────────────────────────────────────────────

@app.command()
def ingest(
    tickers:  Optional[str] = typer.Option(None,           "--tickers",  help="Comma-separated ticker list (default: 10-stock basket)."),
    start:    str           = typer.Option(_DEFAULT_START, "--start",    help="Start date YYYY-MM-DD."),
    end:      str           = typer.Option(_DEFAULT_END,   "--end",      help="End date YYYY-MM-DD."),
    db_path:  str           = typer.Option(_DEFAULT_DB,    "--db-path",  help="Path to DuckDB file."),
    verbose:  bool          = typer.Option(False,          "--verbose",  "-v"),
) -> None:
    """Download OHLCV data via yfinance and store it in DuckDB."""
    _setup_logging(verbose)

    ticker_list: List[str] = (
        [t.strip().upper() for t in tickers.split(",")]
        if tickers else DEFAULT_TICKERS
    )

    console.print(
        f"\n[bold cyan]▶ Ingesting[/] [yellow]{len(ticker_list)}[/] tickers  "
        f"[green]{start}[/] → [green]{end}[/]  "
        f"db=[yellow]{db_path}[/]\n"
    )

    with Ingester(db_path=db_path) as ing:
        ing.ingest(tickers=ticker_list, start=start, end=end)
        stored = ing.available_tickers()

    console.print(
        f"\n[bold green]✓ Done.[/]  "
        f"Database now contains: [cyan]{', '.join(stored)}[/]\n"
    )


# ── features ──────────────────────────────────────────────────────────────────

@app.command()
def features(
    ticker:   str  = typer.Option("AAPL",         "--ticker",   "-t"),
    start:    str  = typer.Option(_DEFAULT_START,  "--start"),
    end:      str  = typer.Option(_DEFAULT_END,    "--end"),
    db_path:  str  = typer.Option(_DEFAULT_DB,     "--db-path"),
    sma_fast: int  = typer.Option(20,              "--sma-fast", help="Fast SMA window (days)."),
    sma_slow: int  = typer.Option(50,              "--sma-slow", help="Slow SMA window (days)."),
    rows:     int  = typer.Option(10,              "--rows",     help="Preview row count."),
    verbose:  bool = typer.Option(False,           "--verbose",  "-v"),
) -> None:
    """Compute technical features for a ticker and show a preview table."""
    _setup_logging(verbose)
    ticker = ticker.upper()
    console.print(f"\n[bold cyan]▶ Computing features for[/] [yellow]{ticker}[/]\n")

    with Ingester(db_path=db_path) as ing:
        price_df = ing.load(ticker, start=start, end=end)

    if price_df.empty:
        console.print(
            f"[bold red]✗ No data for {ticker}.[/]  "
            "Run  [bold]python main.py ingest[/]  first.\n"
        )
        raise typer.Exit(code=1)

    feat_df = compute_features(price_df, sma_fast=sma_fast, sma_slow=sma_slow)
    preview = (
        feat_df[["adj_close", "momentum", "rsi", "volatility", "sma_signal"]]
        .dropna().tail(rows)
    )

    table = Table(
        title=f"{ticker} — Feature Preview (last {rows} rows)",
        box=box.ROUNDED, show_lines=True,
    )
    table.add_column("Date",       style="cyan",   no_wrap=True)
    table.add_column("Adj Close",  justify="right")
    table.add_column("Momentum",   justify="right")
    table.add_column("RSI-14",     justify="right")
    table.add_column("Volatility", justify="right")
    table.add_column("Signal",     justify="center")

    for date_idx, row in preview.iterrows():
        sig = "[green]▲ LONG[/]" if row["sma_signal"] == 1 else "[red]— FLAT[/]"
        table.add_row(
            str(date_idx.date()),
            f"${row['adj_close']:>9.2f}",
            f"{row['momentum']:>+7.2%}",
            f"{row['rsi']:>5.1f}",
            f"{row['volatility']:>6.1%}",
            sig,
        )

    console.print(table)
    console.print()


# ── backtest ──────────────────────────────────────────────────────────────────

@app.command()
def backtest(
    ticker:   str   = typer.Option("AAPL",        "--ticker",   "-t"),
    start:    str   = typer.Option("2020-01-01",   "--start"),
    end:      str   = typer.Option(_DEFAULT_END,   "--end"),
    db_path:  str   = typer.Option(_DEFAULT_DB,    "--db-path"),
    sma_fast: int   = typer.Option(20,             "--sma-fast"),
    sma_slow: int   = typer.Option(50,             "--sma-slow"),
    init_cash:float = typer.Option(100_000.0,      "--cash",     help="Starting portfolio cash ($)."),
    fees:     float = typer.Option(0.001,          "--fees",     help="Round-trip commission (decimal)."),
    verbose:  bool  = typer.Option(False,          "--verbose",  "-v"),
) -> None:
    """Run the SMA-crossover backtest and print performance metrics."""
    _setup_logging(verbose)
    ticker = ticker.upper()
    console.print(
        f"\n[bold cyan]▶ Backtesting[/] [yellow]{ticker}[/]  "
        f"SMA([green]{sma_fast}[/]/[green]{sma_slow}[/])  "
        f"[green]{start}[/] → [green]{end}[/]\n"
    )

    with Ingester(db_path=db_path) as ing:
        price_df = ing.load(ticker, start=start, end=end)

    if price_df.empty:
        console.print(
            f"[bold red]✗ No data for {ticker}.[/]  "
            "Run  [bold]python main.py ingest[/]  first.\n"
        )
        raise typer.Exit(code=1)

    feat_df = compute_features(price_df, sma_fast=sma_fast, sma_slow=sma_slow)
    result  = run_backtest(feat_df, ticker=ticker, init_cash=init_cash, fees=fees)

    table = Table(
        title=f"Backtest Results — {ticker}",
        box=box.ROUNDED, show_lines=True,
    )
    table.add_column("Metric", style="bold cyan", min_width=22)
    table.add_column("Value",  justify="right",   min_width=14)

    def _colour(v: float, fmt: str, good_positive: bool = True) -> str:
        s = format(v, fmt)
        if good_positive:
            return f"[green]{s}[/]" if v >= 0 else f"[red]{s}[/]"
        return f"[red]{s}[/]"

    rows_data = [
        ("Sharpe Ratio",       _colour(result.sharpe_ratio,      "+.3f")),
        ("Max Drawdown",       f"[red]{result.max_drawdown:.2%}[/]"),
        ("Annualised Return",  _colour(result.annualised_return,  "+.2%")),
        ("Total Return",       _colour(result.total_return,       "+.2%")),
        ("Number of Trades",   str(result.num_trades)),
        ("Win Rate",           f"{result.win_rate:.1%}"),
        ("Engine",             str(result.extra.get("engine", "pandas"))),
    ]
    for metric, value in rows_data:
        table.add_row(metric, value)

    console.print(table)
    console.print()


# ── run-all ───────────────────────────────────────────────────────────────────

@app.command(name="run-all")
def run_all(
    tickers:  Optional[str] = typer.Option(None,           "--tickers"),
    start:    str           = typer.Option("2020-01-01",   "--start"),
    end:      str           = typer.Option(_DEFAULT_END,   "--end"),
    db_path:  str           = typer.Option(_DEFAULT_DB,    "--db-path"),
    sma_fast: int           = typer.Option(20,             "--sma-fast"),
    sma_slow: int           = typer.Option(50,             "--sma-slow"),
    verbose:  bool          = typer.Option(False,          "--verbose", "-v"),
) -> None:
    """Ingest → features → backtest for all tickers; print ranked summary."""
    _setup_logging(verbose)

    ticker_list: List[str] = (
        [t.strip().upper() for t in tickers.split(",")]
        if tickers else DEFAULT_TICKERS
    )

    console.print(
        f"\n[bold cyan]▶ Full pipeline for[/] [yellow]{len(ticker_list)}[/] tickers  "
        f"[green]{start}[/] → [green]{end}[/]\n"
    )

    with console.status("[dim][1/3] Ingesting …[/]"):
        with Ingester(db_path=db_path) as ing:
            ing.ingest(tickers=ticker_list, start=start, end=end)
    console.print("  [green]✓[/] Ingest complete")

    results: List[BacktestResult] = []
    with console.status("[dim][2/3] Computing features & backtesting …[/]"):
        with Ingester(db_path=db_path) as ing:
            for t in ticker_list:
                price_df = ing.load(t, start=start, end=end)
                if price_df.empty:
                    console.print(f"  [yellow]skip[/] {t} — no data")
                    continue
                feat_df = compute_features(price_df, sma_fast=sma_fast, sma_slow=sma_slow)
                res = run_backtest(feat_df, ticker=t)
                results.append(res)
    console.print(f"  [green]✓[/] Backtested {len(results)} tickers")

    if not results:
        console.print("\n[bold red]No results to show.[/]\n")
        raise typer.Exit(code=1)

    results.sort(key=lambda r: r.sharpe_ratio, reverse=True)

    table = Table(
        title="Alpha-Pipeline — Full Results (ranked by Sharpe)",
        box=box.ROUNDED, show_lines=True,
    )
    for col, just in [
        ("#",            "right"), ("Ticker",       "left"),
        ("Sharpe",       "right"), ("Max DD",        "right"),
        ("Ann. Return",  "right"), ("Total Return",  "right"),
        ("Trades",       "right"), ("Win Rate",      "right"),
    ]:
        table.add_column(col, justify=just)

    for rank, r in enumerate(results, 1):
        def _g(v: float, fmt: str) -> str:
            s = format(v, fmt)
            return f"[green]{s}[/]" if v >= 0 else f"[red]{s}[/]"

        table.add_row(
            str(rank),
            f"[bold]{r.ticker}[/]",
            _g(r.sharpe_ratio,      "+.3f"),
            f"[red]{r.max_drawdown:.2%}[/]",
            _g(r.annualised_return, "+.2%"),
            _g(r.total_return,      "+.2%"),
            str(r.num_trades),
            f"{r.win_rate:.1%}",
        )

    console.print()
    console.print(table)
    console.print()


# ── portfolio ─────────────────────────────────────────────────────────────────

@app.command()
def portfolio(
    start:     str           = typer.Option("2020-01-01",  "--start",    help="Backtest start date YYYY-MM-DD."),
    end:       str           = typer.Option("2024-01-01",  "--end",      help="Backtest end date YYYY-MM-DD."),
    tickers:   Optional[str] = typer.Option(None,          "--tickers",  help="Comma-separated tickers (default: 10-stock basket)."),
    db_path:   str           = typer.Option(_DEFAULT_DB,   "--db-path",  help="Path to DuckDB file."),
    sma_fast:  int           = typer.Option(20,            "--sma-fast", help="Fast SMA window in days."),
    sma_slow:  int           = typer.Option(50,            "--sma-slow", help="Slow SMA window in days."),
    init_cash: float         = typer.Option(100_000.0,     "--cash",     help="Starting portfolio value ($)."),
    fees:      float         = typer.Option(0.001,         "--fees",     help="Round-trip commission (decimal)."),
    verbose:   bool          = typer.Option(False,         "--verbose",  "-v"),
) -> None:
    """Run an equal-weighted multi-ticker SMA-crossover portfolio backtest.

    Loads all tickers from the DuckDB database, computes the SMA crossover
    signal for each, combines them into an equal-weighted portfolio, and
    prints a Rich table of portfolio-level metrics (Total Return, Sharpe,
    Sortino, Calmar, Max Drawdown) plus a per-ticker Sharpe attribution panel.
    """
    _setup_logging(verbose)

    ticker_list: Optional[List[str]] = (
        [t.strip().upper() for t in tickers.split(",")]
        if tickers else None
    )
    display_tickers = ticker_list or DEFAULT_TICKERS

    console.print(
        f"\n[bold cyan]▶ Portfolio backtest[/]  "
        f"SMA([green]{sma_fast}[/]/[green]{sma_slow}[/])  "
        f"[green]{start}[/] → [green]{end}[/]  "
        f"[yellow]{len(display_tickers)}[/] tickers\n"
    )

    with console.status("[dim]Loading data & computing signals …[/]"):
        result: PortfolioResult = run_portfolio(
            start     = start,
            end       = end,
            tickers   = ticker_list,
            db_path   = db_path,
            init_cash = init_cash,
            fees      = fees,
            sma_fast  = sma_fast,
            sma_slow  = sma_slow,
        )

    # ── Helper: colour a float ────────────────────────────────────────────────
    def _c(v: float, fmt: str, good_positive: bool = True) -> str:
        s = format(v, fmt)
        good = (v >= 0) if good_positive else (v <= 0)
        return f"[bold green]{s}[/]" if good else f"[bold red]{s}[/]"

    # ── Panel 1: Portfolio-level metrics ──────────────────────────────────────
    metrics_table = Table(
        title     = f"Portfolio Metrics  [{result.start_date} → {result.end_date}]",
        box       = box.ROUNDED,
        show_lines= True,
        title_style = "bold",
    )
    metrics_table.add_column("Metric",         style="bold cyan", min_width=22)
    metrics_table.add_column("Value",          justify="right",   min_width=14)
    metrics_table.add_column("Interpretation", style="dim",       min_width=34)

    _METRIC_ROWS = [
        (
            "Total Return",
            _c(result.total_return, "+.2%"),
            "Cumulative strategy return",
        ),
        (
            "Annualised Return (CAGR)",
            _c(result.annualised_return, "+.2%"),
            "Compound annual growth rate",
        ),
        (
            "Sharpe Ratio",
            _c(result.sharpe_ratio, "+.3f"),
            "Return / total vol  (>1.0 = good)",
        ),
        (
            "Sortino Ratio",
            _c(result.sortino_ratio, "+.3f"),
            "Return / downside vol  (>1.0 = good)",
        ),
        (
            "Calmar Ratio",
            _c(result.calmar_ratio, "+.3f"),
            "Ann. return / max drawdown  (>0.5 = good)",
        ),
        (
            "Max Drawdown",
            f"[bold red]{result.max_drawdown:.2%}[/]",
            "Worst peak-to-trough equity decline",
        ),
        (
            "Tickers",
            str(len(result.tickers)),
            ", ".join(result.tickers),
        ),
        (
            "Engine",
            str(result.extra.get("engine", "pandas")),
            f"{result.extra.get('trading_days', '?')} trading days",
        ),
    ]

    for metric, value, interp in _METRIC_ROWS:
        metrics_table.add_row(metric, value, interp)

    console.print(metrics_table)
    console.print()

    # ── Panel 2: Per-ticker Sharpe attribution ────────────────────────────────
    if result.per_ticker_sharpe:
        attr_table = Table(
            title      = "Per-Ticker Sharpe Attribution",
            box        = box.SIMPLE_HEAVY,
            show_lines = False,
            title_style= "bold",
        )
        attr_table.add_column("Ticker", style="bold", min_width=8)
        attr_table.add_column("Sharpe", justify="right", min_width=10)
        attr_table.add_column("Contribution", min_width=28)

        # sort descending by Sharpe
        sorted_sharpes = sorted(
            result.per_ticker_sharpe.items(), key=lambda x: x[1], reverse=True
        )
        max_abs = max(abs(v) for _, v in sorted_sharpes) or 1.0

        for tkr, sh in sorted_sharpes:
            bar_len  = int(abs(sh) / max_abs * 20)
            bar_char = "█" if sh >= 0 else "░"
            colour   = "green" if sh >= 0 else "red"
            bar      = f"[{colour}]{bar_char * bar_len}[/]"
            attr_table.add_row(
                tkr,
                _c(sh, "+.3f"),
                bar,
            )

        console.print(attr_table)
        console.print()


# ── validate ──────────────────────────────────────────────────────────────────

@app.command()
def validate(
    ticker:       str   = typer.Option("AAPL",       "--ticker",       "-t",   help="Ticker symbol to validate."),
    start:        str   = typer.Option(_DEFAULT_START,"--start",                help="Filter start date YYYY-MM-DD."),
    end:          str   = typer.Option(_DEFAULT_END,  "--end",                  help="Filter end date YYYY-MM-DD."),
    db_path:      str   = typer.Option(_DEFAULT_DB,   "--db-path",              help="Path to DuckDB file."),
    reports_dir:  str   = typer.Option("reports",     "--reports-dir",          help="Directory for JSON reports."),
    max_gap_days: int   = typer.Option(5,             "--max-gap-days",         help="Max tolerated trading-date gap (calendar days)."),
    verbose:      bool  = typer.Option(False,         "--verbose",     "-v"),
) -> None:
    """Run data-quality validation on a stored ticker and display results.

    Loads the ticker's OHLCV data from DuckDB, then runs the full
    :class:`~alpha_pipeline.validate.OHLCVValidator` suite:

    \b
      1. no_null_close    — zero nulls in the Close column
      2. no_null_volume   — zero nulls in the Volume column
      3. high_gte_close   — High >= Close for every row
      4. close_gte_low    — Close >= Low for every row
      5. date_contiguity  — no gap between trading dates > max_gap_days

    A JSON report is always written to ``reports/`` regardless of outcome.
    Exits with code 1 if any check fails.
    """
    _setup_logging(verbose)
    ticker = ticker.upper()

    console.print(
        f"\n[bold cyan]▶ Validating[/] [yellow]{ticker}[/]  "
        f"[green]{start}[/] → [green]{end}[/]\n"
    )

    # Load data from DuckDB
    with Ingester(db_path=db_path) as ing:
        price_df = ing.load(ticker, start=start, end=end)

    if price_df.empty:
        console.print(
            f"[bold red]✗ No data for {ticker}.[/]  "
            "Run  [bold]python main.py ingest[/]  first.\n"
        )
        raise typer.Exit(code=1)

    # Run validation
    validator = OHLCVValidator(reports_dir=reports_dir, max_gap_days=max_gap_days)
    with console.status("[dim]Running validation suite …[/]"):
        report: ValidationReport = validator.validate(price_df, ticker)

    # ── Results table ─────────────────────────────────────────────────────────
    overall_colour = "bold green" if report.overall_passed else "bold red"
    overall_label  = "PASSED ✓" if report.overall_passed else "FAILED ✗"

    results_table = Table(
        title      = f"Validation Results — {ticker}",
        box        = box.ROUNDED,
        show_lines = True,
        title_style= "bold",
    )
    results_table.add_column("Check",   style="bold cyan", min_width=20)
    results_table.add_column("Status",  justify="center",  min_width=10)
    results_table.add_column("Details", min_width=44)

    _CHECK_DESCRIPTIONS: dict = {
        "no_null_close":   "Close column has zero null values",
        "no_null_volume":  "Volume column has zero null values",
        "high_gte_close":  "High ≥ Close for every row",
        "close_gte_low":   "Close ≥ Low for every row",
        "date_contiguity": f"No trading-date gap > {max_gap_days} calendar days",
    }

    for name, check in report.checks.items():
        status = "[bold green]✓ PASS[/]" if check.passed else "[bold red]✗ FAIL[/]"
        desc   = _CHECK_DESCRIPTIONS.get(name, name)

        if check.passed:
            detail_str = f"[dim]{desc}[/]"
        else:
            parts = []
            for k, v in check.details.items():
                if k == "gaps" and isinstance(v, list) and v:
                    gap_strs = [f"{g['from']} → {g['to']} ({g['days']}d)" for g in v[:3]]
                    parts.append(f"gaps: {'; '.join(gap_strs)}")
                elif k not in ("max_gap_threshold",):
                    parts.append(f"{k}: {v}")
            detail_str = f"[red]{desc}[/]  [dim]|  {',  '.join(parts)}[/]" if parts else f"[red]{desc}[/]"

        results_table.add_row(name, status, detail_str)

    console.print(results_table)

    # ── Summary footer ────────────────────────────────────────────────────────
    console.print(
        f"\n  Overall : [{overall_colour}]{overall_label}[/]\n"
        f"  Engine  : [dim]{report.engine}[/]\n"
        f"  Rows    : [dim]{report.row_count:,}[/]\n"
        f"  Report  : [yellow]{report.report_path}[/]\n"
    )

    if not report.overall_passed:
        raise typer.Exit(code=1)


# ── schedule ──────────────────────────────────────────────────────────────────

@app.command()
def schedule(
    tickers:      Optional[str] = typer.Option(
        None,         "--tickers",
        help="Comma-separated ticker list (default: 10-stock basket).",
    ),
    db_path:      str           = typer.Option(
        _DEFAULT_DB,  "--db-path",
        help="Path to DuckDB file.",
    ),
    log_dir:      str           = typer.Option(
        "logs",       "--log-dir",
        help="Directory for pipeline.log (rotating, 10 MB × 5 backups).",
    ),
    hour:         int           = typer.Option(
        18,           "--hour",
        help="UTC hour for the daily cron trigger (0–23).",
    ),
    minute:       int           = typer.Option(
        0,            "--minute",
        help="UTC minute for the daily cron trigger (0–59).",
    ),
    ingest_start: str           = typer.Option(
        "2015-01-01", "--ingest-start",
        help="Earliest date fetched on each scheduled run (YYYY-MM-DD).",
    ),
    run_now:      bool          = typer.Option(
        False,        "--run-now",
        help="Fire one pipeline run immediately on startup, then keep scheduling.",
        is_flag=True,
    ),
    verbose:      bool          = typer.Option(
        False,        "--verbose", "-v",
    ),
) -> None:
    """Start the APScheduler cron daemon.

    Automatically refreshes OHLCV data for all configured tickers every
    weekday at ``--hour:--minute`` UTC (default 18:00), then recomputes all
    technical features.  Every run is logged to ``logs/pipeline.log`` using a
    rotating file handler (10 MB cap, 5 backups kept).  A Rich summary panel
    is printed to the terminal after each run.

    \b
    The scheduler runs in the foreground and blocks until Ctrl-C.
    To run it in the background, use your OS process manager:

        nohup python main.py schedule &           # Unix
        start /B python main.py schedule          # Windows

    Examples
    --------
    \b
      python main.py schedule                          # default basket, 18:00 UTC
      python main.py schedule --tickers AAPL,MSFT      # custom basket
      python main.py schedule --run-now                # fire immediately, then wait
      python main.py schedule --hour 9 --minute 30     # 09:30 UTC
    """
    _setup_logging(verbose)

    ticker_list: Optional[List[str]] = (
        [t.strip().upper() for t in tickers.split(",")]
        if tickers else None
    )

    run_scheduler(
        tickers      = ticker_list,
        db_path      = db_path,
        log_dir      = log_dir,
        hour         = hour,
        minute       = minute,
        ingest_start = ingest_start,
        run_now      = run_now,
        background   = False,   # blocking — user sees the panel; Ctrl-C to stop
    )


# ── sync-db ───────────────────────────────────────────────────────────────────

@app.command(name="sync-db")
def sync_db(
    db_path: str           = typer.Option(_DEFAULT_DB,            "--db-path",  help="Path to DuckDB file."),
    bucket:  Optional[str] = typer.Option(None,                   "--bucket",   help="S3 bucket (default: DUCKDB_S3_BUCKET env var or alpha-pipeline-duckdb)."),
    key:     Optional[str] = typer.Option(None,                   "--key",      help="S3 object key (default: DUCKDB_S3_KEY env var or data/prices.duckdb)."),
    verbose: bool          = typer.Option(False,                   "--verbose",  "-v"),
) -> None:
    """Manually upload prices.duckdb to S3 for Lambda access.

    This is called automatically at the end of every ``ingest`` run.
    Use this command to push an existing database snapshot without
    re-running a full ingestion.

    Examples
    --------
    \\b
      python main.py sync-db
      python main.py sync-db --bucket my-custom-bucket --key snapshots/prices.duckdb
    """
    _setup_logging(verbose)

    console.print(f"\n[bold cyan]▶ Syncing[/] [yellow]{db_path}[/] to S3 …\n")

    with Ingester(db_path=db_path) as ing:
        try:
            s3_key, size_mb, ts = ing.sync_duckdb_to_s3(bucket=bucket or None, key=key or None)
        except FileNotFoundError as exc:
            console.print(f"[bold red]✗ {exc}[/]\n")
            raise typer.Exit(code=1)
        except Exception as exc:
            console.print(f"[bold red]✗ S3 upload failed:[/] {exc}\n")
            raise typer.Exit(code=1)

    console.print(
        f"[bold green]✓ Uploaded.[/]  "
        f"Key=[yellow]{s3_key}[/]  "
        f"Size=[cyan]{size_mb:.2f} MB[/]  "
        f"At=[dim]{ts}[/]\n"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()
