"""Shared test helpers: deterministic WAV generation, offline settings, fake Hex backend."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import Any

from speech_router.config import Settings
from speech_router.hex_client import HexConnection, HexTranscript


def make_pcm_wav(
    *,
    seconds: float = 0.5,
    sample_rate: int = 16000,
    channels: int = 1,
    frequency: float = 440.0,
    amplitude: float = 0.1,
) -> bytes:
    """Build a deterministic 16-bit PCM WAV: a sine tone, or silence with ``amplitude=0``."""
    frame_count = int(round(seconds * sample_rate))
    peak = int(32767 * amplitude)
    frames = bytearray()
    for index in range(frame_count):
        value = int(round(peak * math.sin(2 * math.pi * frequency * index / sample_rate))) if peak else 0
        frames.extend(struct.pack("<h", value) * channels)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(bytes(frames))
    return buffer.getvalue()


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Offline-safe settings: discovery points at a path that cannot exist."""
    defaults: dict[str, Any] = {
        "mock": True,
        "hex_discovery_path": tmp_path / "missing-hex" / "local-api.json",
    }
    defaults.update(overrides)
    return Settings(**defaults)


class FakeHexClient:
    """Duck-typed offline stand-in for ``HexClient`` (no sockets, no requests)."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reachable: bool = True,
        health_error: str | None = None,
        transcripts: dict[str, Any] | None = None,
    ) -> None:
        self.models = models
        self.reachable = reachable
        self.health_error = health_error
        self.transcripts = transcripts or {}
        self.calls: list[dict[str, Any]] = []

    def resolve(self) -> HexConnection:
        return HexConnection(
            base_url="http://127.0.0.1:59999", token="test-token", api_version="2", source="test"
        )

    def check_health(self, conn: HexConnection) -> dict[str, Any]:
        return {
            "reachable": self.reachable,
            "hex_version": "3.9.1" if self.reachable else None,
            "api_version": "2",
            "error": None if self.reachable else (self.health_error or "Hex is not reachable."),
        }

    def probe_models(self, conn: HexConnection) -> tuple[list[str] | None, str | None]:
        return self.models, None

    def list_models(self, conn: HexConnection) -> list[str] | None:
        return self.models

    def transcribe(
        self, conn: HexConnection, wav: bytes, *, model_id: str, language: str | None = None
    ) -> HexTranscript:
        self.calls.append(
            {"wav": wav, "model_id": model_id, "language": language, "token": conn.token}
        )
        outcome = self.transcripts.get(
            model_id, HexTranscript(transcript=f"hex transcript from {model_id}", duration_ms=1234)
        )
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
