# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first for better layer caching. The postgres and otel
# extras are included so the image can run the durable task store and export
# traces (see docker-compose.yml); both stay optional for anyone installing the
# package, and tracing stays off unless EAP_OTEL_ENABLED is set.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres,otel]"

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# Basic container healthcheck against the app's health endpoint.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# uvicorn's access log is off: the app already logs every request as JSON
# (``request.completed``) with its request ID, so a second, plain-text line per
# request would only duplicate it.
CMD ["uvicorn", "enterprise_agent_platform.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
