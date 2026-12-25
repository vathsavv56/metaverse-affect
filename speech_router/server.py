"""CLI entry point: ``python -m speech_router.server``.

Configuration comes from the environment (see README): ``HOST`` defaults to
``127.0.0.1`` and ``PORT`` defaults to ``8790``.
"""

from __future__ import annotations

import os


def main() -> None:
    """Start uvicorn with the app built from environment settings."""
    import uvicorn

    from .app import create_app
    from .config import Settings

    settings = Settings.from_env()
    log_level = (os.environ.get("LOG_LEVEL") or "info").strip().lower() or "info"
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level=log_level)


if __name__ == "__main__":
    main()
