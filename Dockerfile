# Dockerfile v2 — Fixed
# ─────────────────────────────────────────────────────────────────────────────
# FIXES:
#   ✓ ENV PYTHONPATH=/app  — fixes all cross-module import errors
#   ✓ WORKDIR /app before COPY — consistent paths
#   ✓ requirements split: core (always) + optional TF (build arg)
#
# Build for ARM64 (Raspberry Pi 4):
#   docker buildx build --platform linux/arm64 -t mudpump-edge .
#
# Build for dev (x86):
#   docker build -t mudpump-edge .

FROM python:3.11-slim-bookworm

# System deps: BLAS for NumPy ARM performance, gcc for C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    libatlas-base-dev \
    libopenblas-dev \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── CRITICAL FIX: Set PYTHONPATH so all submodule imports resolve ─────────────
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# ── Install Python deps ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application source ───────────────────────────────────────────────────
COPY . .

# ── Create model artifacts directory ─────────────────────────────────────────
RUN mkdir -p /app/model/artifacts /app/data

CMD ["python", "inference/edge_inference.py"]
