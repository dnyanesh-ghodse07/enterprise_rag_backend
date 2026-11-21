"""
Gunicorn production configuration.

Gunicorn is the PROCESS MANAGER.
Uvicorn is the ASYNC SERVER.
Together they handle production traffic.

WORKER FORMULA:
  workers = 2 × CPU_cores + 1
  
  Why: CPU-bound tasks use 1 worker per core.
  The +1 handles the case where one worker is doing I/O.
  For I/O-heavy apps (like ours), async workers (Uvicorn)
  handle thousands of connections per worker.
"""

import multiprocessing
import os

# ─── Server Socket ────────────────────────────────────
bind = "0.0.0.0:8000"

# ─── Workers ──────────────────────────────────────────
# Use Uvicorn workers for async support
worker_class = "uvicorn.workers.UvicornWorker"

# Number of worker processes
# Default: 2 × CPU cores + 1
# Override with GUNICORN_WORKERS env var
workers = int(os.getenv("GUNICORN_WORKERS", 2 * multiprocessing.cpu_count() + 1))

# Max requests before worker restart (prevents memory leaks)
max_requests = 1000
max_requests_jitter = 100  # Random 0-100 added to prevent all workers restarting at once

# ─── Timeouts ─────────────────────────────────────────
# Request timeout (seconds)
# Set high because AI responses can take 30-60 seconds
timeout = 120

# Graceful shutdown timeout
graceful_timeout = 30

# Keep-alive connections
keepalive = 5

# ─── Logging ──────────────────────────────────────────
# Log to stdout (Docker captures this)
accesslog = "-"
errorlog = "-"
loglevel = os.getenv("LOG_LEVEL", "info")

# Access log format
access_log_format = (
    '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s '
    '"%(f)s" "%(a)s" %(D)s'
)

# ─── Process Naming ──────────────────────────────────
proc_name = "cognix-backend"

# ─── Server Hooks ─────────────────────────────────────
def on_starting(server):
    """Called just before the master process is initialized."""
    server.log.info("Cognix backend starting...")

def on_reload(server):
    """Called to recycle workers during a reload."""
    server.log.info("Cognix backend reloading...")

def worker_exit(server, worker):
    """Called when a worker exits."""
    server.log.info(f"Worker {worker.pid} exited")
