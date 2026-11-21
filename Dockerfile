# ═══════════════════════════════════════════════════════
# COGNIX BACKEND — Production Dockerfile
# Multi-stage build for minimal image size.
#
# Stage 1 (builder): Install all dependencies
# Stage 2 (runner):  Copy only runtime files
#
# Result: ~250MB instead of ~1.5GB
# ═══════════════════════════════════════════════════════

# ─── Stage 1: Builder ──────────────────────────────────
FROM python:3.12-slim AS builder

# Install system dependencies needed for building
# (gcc for C extensions, pg headers for psycopg2)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
# (keeps dependencies isolated even inside the container)
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
# COPY this FIRST for Docker layer caching:
# If code changes but dependencies don't, this layer is cached.
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# ─── Stage 2: Runner ──────────────────────────────────
FROM python:3.12-slim AS runner

# Install runtime-only system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (SECURITY: never run as root in production)
RUN groupadd --gid 1000 cognix && \
    useradd --uid 1000 --gid cognix --shell /bin/bash --create-home cognix

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=cognix:cognix . .

# Copy and set permissions on entrypoint script
COPY --chown=cognix:cognix entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Switch to non-root user
USER cognix

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# Health check — Docker uses this to know if the container is healthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health/live || exit 1

# Expose the port
EXPOSE 8000

# Start the application
ENTRYPOINT ["/entrypoint.sh"]
CMD ["gunicorn", "app.main:app", \
    "--config", "gunicorn.conf.py", \
    "--bind", "0.0.0.0:8000"]
