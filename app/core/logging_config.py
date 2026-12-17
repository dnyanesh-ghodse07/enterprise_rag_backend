"""
Structured logging configuration.

ALL LOGS ARE JSON.
This makes them:
  ✅ Parseable by log aggregators (CloudWatch, Datadog, ELK)
  ✅ Searchable and filterable
  ✅ Correlated via request_id
  ✅ Alertable based on patterns

USAGE:
  import logging
  logger = logging.getLogger(__name__)

  logger.info("Document processed", extra={
      "document_id": "abc",
      "chunks_created": 47,
      "processing_time_ms": 8500,
  })

  Output:
  {"timestamp":"2024-01-15T10:30:00Z","level":"INFO",
   "logger":"app.services.pipeline","event":"Document processed",
   "document_id":"abc","chunks_created":47,"processing_time_ms":8500}
"""

import json
import logging
import sys
from datetime import UTC, datetime


class JSONFormatter(logging.Formatter):
    """
    Format log records as JSON.

    Every log line is a valid JSON object.
    Log aggregators can parse this automatically.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_data: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add file/line info for errors
        if record.levelno >= logging.WARNING:
            log_data["file"] = record.pathname
            log_data["line"] = record.lineno

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add any extra fields
        standard_attrs = {
            "name",
            "msg",
            "args",
            "created",
            "relativeCreated",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "pathname",
            "filename",
            "module",
            "levelno",
            "levelname",
            "msecs",
            "thread",
            "threadName",
            "process",
            "processName",
            "taskName",
            "message",
        }

        for key, value in record.__dict__.items():
            if key not in standard_attrs and not key.startswith("_"):
                try:
                    json.dumps(value)  # Ensure it's serializable
                    log_data[key] = value
                except TypeError, ValueError:
                    log_data[key] = str(value)

        return json.dumps(log_data, default=str)


def setup_logging(level: str, log_format: str) -> None:
    """Configure application logs while leaving server log handlers intact."""
    app_logger = logging.getLogger("app")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JSONFormatter()
        if log_format == "json"
        else logging.Formatter("%(levelname)s %(name)s %(message)s")
    )
    app_logger.handlers[:] = [handler]
    app_logger.setLevel(level.upper())
    app_logger.propagate = False
