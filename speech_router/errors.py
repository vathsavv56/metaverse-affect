"""Error types shared across the speech router."""

from __future__ import annotations

from typing import Any


class SpeechRouterError(Exception):
    """An error that maps directly to an HTTP error response.

    Rendered by the FastAPI exception handler as::

        {"detail": {"code": "...", "message": "...", "hint": "...", ...}}
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        hint: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.hint = hint
        self.extra = dict(extra or {})

    def to_payload(self) -> dict[str, Any]:
        """Return the JSON-serialisable response body for this error."""
        detail: dict[str, Any] = {**self.extra, "code": self.code, "message": self.message}
        if self.hint:
            detail["hint"] = self.hint
        return {"detail": detail}
