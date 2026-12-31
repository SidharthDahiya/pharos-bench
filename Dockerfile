FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    SWARM_GLASS_READONLY=1 \
    SWARM_GLASS_ROOT=/app

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY results ./results
COPY artifacts ./artifacts
COPY report ./report
COPY src ./src

# Zero API keys required or embedded in production: serves only verified static JSONL/JSON artifacts.
RUN pip install --no-cache-dir . && \
    adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn swarm_glass.web.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
