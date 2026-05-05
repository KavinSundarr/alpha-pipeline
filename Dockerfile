# ── Stage 1: dependency builder ───────────────────────────────────────────────
# Compile / download all wheels in an isolated layer so the final image stays
# lean and the heavy compile step is cached separately.
FROM python:3.11-slim AS builder

# Build tools required by some wheels (duckdb, numpy, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libffi-dev \
        libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy only requirements first so this layer is rebuilt only when deps change.
COPY requirements.txt .

# Pin numpy before vectorbt to avoid the NumPy 2 conflict.
RUN pip install --upgrade pip \
 && pip install --no-cache-dir "numpy==1.26.4" \
 && pip install --no-cache-dir -r requirements.txt \
        --target /build/site-packages


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="alpha-pipeline"
LABEL description="Quant data-engineering pipeline: ingest → features → backtest"
LABEL org.opencontainers.image.source="https://github.com/your-org/alpha-pipeline"

# Minimal runtime deps (no compilers needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /build/site-packages /usr/local/lib/python3.11/site-packages

# Copy project source
COPY . .

# Ensure runtime directories exist
RUN mkdir -p data logs reports

# Expose Streamlit port (used only by the dashboard service)
EXPOSE 8501

# Default entrypoint — override CMD in docker-compose for each service
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
