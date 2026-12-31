# Stage 1: Minimal static build stage (NO numpy/scipy/statsmodels/pandas/matplotlib!)
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install only the 2 lightweight libraries needed to render Jinja templates & Pydantic schemas
RUN pip install --no-cache-dir "jinja2>=3.1.4,<4.0.0" "pydantic>=2.9.0,<3.0.0"

COPY src/pharos_bench ./src/pharos_bench
COPY artifacts ./artifacts
COPY results ./results
COPY report ./report
COPY scripts/build_static_site.py ./scripts/build_static_site.py

# Generate verified zero-key static bundle into /app/dist
RUN python scripts/build_static_site.py --root /app --out /app/dist

# Stage 2: Ultra-slim ~40 MB nginx:alpine Cloud Run container (~0.6-1s cold start, 0 Python boot)
FROM nginx:1.27-alpine

ENV PORT=8080

COPY deploy/nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 8080
