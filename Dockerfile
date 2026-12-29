# syntax=docker/dockerfile:1

# --- Stage 1: Build React + Vite frontend ---
FROM node:22-slim AS frontend-builder
WORKDIR /app

COPY shared/schemas ./shared/schemas
COPY frontend/package.json frontend/package-lock.json ./frontend/
WORKDIR /app/frontend
RUN npm ci

COPY frontend/ ./
RUN npm run build

# --- Stage 2: Python FastAPI + OpenCV + OR-Tools runtime ---
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    STRIPLINT_ENV=production \
    STRIPLINT_COOKIE_SECURE=true \
    STRIPLINT_DATA_DIR=/tmp/striplint_data \
    PORT=8080

# Minimal shared library required by opencv-python-headless on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend ./backend
COPY shared ./shared
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /tmp/striplint_data \
    && chown -R appuser:appuser /app /tmp/striplint_data

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
