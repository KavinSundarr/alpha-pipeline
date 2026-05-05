@echo off
:: ============================================================
:: test.bat  —  alpha-pipeline test runner for Windows CMD
::
:: Usage:
::   test                   Full suite + coverage (default)
::   test fast              Stop at first failure, no coverage
::   test unit              Feature unit tests only
::   test integration       Integration tests only
::   test validation        Validation tests only
::   test coverage          HTML coverage report only
::   test clean             Remove .coverage and htmlcov\
::   test help              Show this message
:: ============================================================

setlocal

set TARGET=%1
if "%TARGET%"=="" set TARGET=all

:: ── full suite with coverage ──────────────────────────────────
if /I "%TARGET%"=="all" (
    echo.
    echo [alpha-pipeline] Running full test suite with coverage...
    echo.
    pytest tests/ ^
        -v ^
        --tb=short ^
        --cov=alpha_pipeline ^
        --cov-report=term-missing ^
        --cov-report=html:htmlcov
    goto :done
)

:: ── stop at first failure, no coverage ───────────────────────
if /I "%TARGET%"=="fast" (
    echo.
    echo [alpha-pipeline] Running tests (fast mode — stop on first failure)...
    echo.
    pytest tests/ -v -x --no-cov
    goto :done
)

:: ── feature unit tests only ───────────────────────────────────
if /I "%TARGET%"=="unit" (
    echo.
    echo [alpha-pipeline] Running feature unit tests...
    echo.
    pytest tests/test_features.py -v --no-cov
    goto :done
)

:: ── integration tests only ────────────────────────────────────
if /I "%TARGET%"=="integration" (
    echo.
    echo [alpha-pipeline] Running integration tests...
    echo.
    pytest tests/test_integration.py -v --no-cov
    goto :done
)

:: ── validation tests only ─────────────────────────────────────
if /I "%TARGET%"=="validation" (
    echo.
    echo [alpha-pipeline] Running validation tests...
    echo.
    pytest tests/test_validation.py -v --no-cov
    goto :done
)

:: ── html coverage report only ─────────────────────────────────
if /I "%TARGET%"=="coverage" (
    echo.
    echo [alpha-pipeline] Generating coverage report...
    echo.
    pytest tests/ ^
        --cov=alpha_pipeline ^
        --cov-report=html:htmlcov ^
        --no-header -q
    echo.
    echo Coverage report saved to: htmlcov\index.html
    goto :done
)

:: ── remove coverage artefacts ─────────────────────────────────
if /I "%TARGET%"=="clean" (
    echo.
    echo [alpha-pipeline] Cleaning coverage artefacts...
    if exist htmlcov      rmdir /s /q htmlcov
    if exist .coverage    del /f /q .coverage
    if exist .coverage.*  del /f /q .coverage.*
    echo Done.
    goto :done
)

:: ── help ──────────────────────────────────────────────────────
if /I "%TARGET%"=="help" (
    echo.
    echo alpha-pipeline test runner
    echo --------------------------
    echo   test                  Full suite + coverage
    echo   test fast             Stop at first failure, no coverage
    echo   test unit             Feature unit tests only
    echo   test integration      Integration tests only
    echo   test validation       Validation tests only
    echo   test coverage         HTML coverage report
    echo   test clean            Remove .coverage and htmlcov\
    echo   test help             Show this message
    echo.
    echo Tip: open htmlcov\index.html in your browser after running coverage.
    echo.
    goto :done
)

:: ── unknown target ────────────────────────────────────────────
echo.
echo Unknown target: %TARGET%
echo Run  test help  to see available targets.
echo.
exit /b 1

:done
endlocal
