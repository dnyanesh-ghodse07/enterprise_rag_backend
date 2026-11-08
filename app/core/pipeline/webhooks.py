"""
Webhook dispatcher — notifies external systems of events.

EVENTS:
  document.processing.started   → Processing began
  document.processing.completed → Processing finished successfully
  document.processing.failed    → Processing failed after retries

SECURITY:
  Each webhook request includes an HMAC-SHA256 signature
  in the X-Cognix-Signature header. The recipient verifies
  this using their shared secret.
"""

import hashlib
import hmac
import json
import logging
import time
from typing import Any

import httpx

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


async def dispatch_webhook(
    url: str,
    event: str,
    data: dict[str, Any],
    secret: str | None = None,
) -> bool:
    """
    Send a webhook notification.
    
    Returns True if the webhook was delivered successfully.
    """
    payload = {
        "event": event,
        "timestamp": time.time(),
        "data": data,
    }
    
    body = json.dumps(payload)
    
    # Calculate HMAC signature
    headers = {
        "Content-Type": "application/json",
        "X-Cognix-Event": event,
    }
    
    if secret:
        signature = hmac.new(
            secret.encode(),
            body.encode(),
            hashlib.sha256,
        ).hexdigest()
        headers["X-Cognix-Signature"] = f"sha256={signature}"
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                content=body,
                headers=headers,
                timeout=settings.webhook_timeout_seconds,
            )
            
            if response.status_code < 300:
                logger.info(f"Webhook delivered: {event} → {url}")
                return True
            else:
                logger.warning(
                    f"Webhook failed: {url} returned {response.status_code}"
                )
                return False
    
    except Exception as e:
        logger.error(f"Webhook error: {url}: {e}")
        return False
