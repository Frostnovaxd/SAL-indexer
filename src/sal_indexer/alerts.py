"""Optional, throttled Resend email alert hook for worker stalls and repeated errors."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RESEND_API_URL = "https://api.resend.com/emails"
DEFAULT_USER_AGENT = "SAL-indexer/0.1 (+https://github.com/Frostnovaxd/SAL-indexer)"


class ResendAlerter:
    """Sends throttled operational alerts via Resend (`POST https://api.resend.com/emails`).

    Disabled (no-op) unless `api_key`, `alert_from`, and `alert_to` are all configured.
    Enforces at most one alert per `error_class` every `cooldown_seconds` (default 30 min).
    """

    def __init__(
        self,
        api_key: str = "",
        alert_from: str = "",
        alert_to: str = "",
        cooldown_seconds: int = 1800,
        timeout: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.alert_from = alert_from.strip()
        self.alert_to = [addr.strip() for addr in alert_to.split(",") if addr.strip()]
        self.cooldown_seconds = max(1, int(cooldown_seconds))
        self.timeout = timeout
        self._clock = clock
        self._external_client = client
        self._last_sent: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.alert_from and self.alert_to)

    def _should_send(self, error_class: str, now: float) -> bool:
        last = self._last_sent.get(error_class)
        if last is None:
            return True
        return (now - last) >= self.cooldown_seconds

    def _idempotency_key(self, error_class: str, now: float) -> str:
        bucket = int(now // self.cooldown_seconds)
        raw = f"sal-indexer:{error_class}:{bucket}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:48]

    async def notify(self, error_class: str, subject: str, body: str) -> bool:
        """Send an alert email if enabled and outside the per-error-class cooldown window.

        Returns True if an alert was sent, False if disabled, throttled, or failed.
        """
        if not self.enabled:
            return False

        now = self._clock()
        if not self._should_send(error_class, now):
            logger.debug("Alert suppressed for error_class=%r (cooldown active).", error_class)
            return False

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
            "Idempotency-Key": self._idempotency_key(error_class, now),
        }
        payload = {
            "from": self.alert_from,
            "to": self.alert_to,
            "subject": subject,
            "text": body,
        }

        try:
            async with self._client_context() as client:
                resp = await client.post(
                    RESEND_API_URL,
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(self.timeout),
                )
                resp.raise_for_status()
            self._last_sent[error_class] = now
            logger.info("Sent Resend alert for error_class=%r.", error_class)
            return True
        except Exception:
            logger.exception("Failed to send Resend alert for error_class=%r.", error_class)
            return False

    def _client_context(self) -> _AsyncClientCtx:
        return _AsyncClientCtx(self._external_client, self.timeout)


class _AsyncClientCtx:
    def __init__(self, external: httpx.AsyncClient | None, timeout: float) -> None:
        self._external = external
        self._timeout = timeout
        self._owned: httpx.AsyncClient | None = None

    async def __aenter__(self) -> httpx.AsyncClient:
        if self._external is not None:
            return self._external
        self._owned = httpx.AsyncClient(timeout=httpx.Timeout(self._timeout))
        return self._owned

    async def __aexit__(self, *args: Any) -> None:
        if self._owned is not None:
            await self._owned.aclose()
