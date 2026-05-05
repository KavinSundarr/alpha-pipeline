# ── alpha-pipeline Makefile ───────────────────────────────────────────────────
#
# Windows users: install `make` via Chocolatey (`choco install make`) or run
# the pytest commands directly from the recipes below.
# Git Bash / WSL users: `make` works out of the box.
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: test test-fast test-unit test-integration test-validation \
        coverage clean-cov install install-dev help

# ── Primary target ────────────────────────────────────────────────────────────

## Run the full test suite with coverage (HTML + terminal report)
test:
	pytest tests/ \
	    -v \
	    --tb=short \
	    --cov=alpha_pipeline \
	    --cov-report=term-missing \
	    --cov-report=html:htmlcov

# ── Faster variants ───────────────────────────────────────────────────────────

## Run all tests but stop at the first failure, no coverage
test-fast:
	pytest tests/ -v -x --no-cov

## Unit tests only (features)
test-unit:
	pytest tests/test_features.py -v --no-cov

## Integration tests only (ingest → features → backtest)
test-integration:
	pytest tests/test_integration.py -v --no-cov

## Validation tests only
test-validation:
	pytest tests/test_validation.py -v --no-cov

# ── Coverage ──────────────────────────────────────────────────────────────────

## Open the HTML coverage report in the default browser
coverage:
	pytest tests/ \
	    --cov=alpha_pipeline \
	    --cov-report=html:htmlcov \
	    --no-header -q
	@echo ""
	@echo "Coverage report: htmlcov/index.html"

## Remove coverage artefacts
clean-cov:
	rm -rf htmlcov .coverage .coverage.*

# ── Dependency installation ───────────────────────────────────────────────────

## Install runtime dependencies
install:
	pip install -r requirements.txt

## Install runtime + development/test dependencies
install-dev:
	pip install -r requirements.txt -r requirements-dev.txt

# ── Help ─────────────────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "alpha-pipeline — available make targets"
	@echo "───────────────────────────────────────"
	@echo "  make test              Full suite + coverage (default)"
	@echo "  make test-fast         Stop at first failure, no coverage"
	@echo "  make test-unit         Feature unit tests only"
	@echo "  make test-integration  Integration tests only"
	@echo "  make test-validation   Validation tests only"
	@echo "  make coverage          HTML coverage report"
	@echo "  make clean-cov         Remove .coverage / htmlcov/"
	@echo "  make install           pip install requirements.txt"
	@echo "  make install-dev       pip install requirements + dev deps"
	@echo ""
