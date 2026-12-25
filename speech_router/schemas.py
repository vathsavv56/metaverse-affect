"""Pydantic models for request bodies and successful responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModeName = Literal["auto", "indic", "foreign"]
ProviderName = Literal["hex", "mock"]
RouteName = Literal["indic", "foreign"]


class TranscribeResponse(BaseModel):
    """Successful response from ``POST /api/transcribe``."""

    transcript: str = Field(description="Transcribed text (may be empty for silence).")
    provider: ProviderName = Field(description="Provider that produced the transcript.")
    model: str = Field(description="Friendly model label, e.g. 'SraVaani-Q8' or 'Cohere Transcribe'.")
    model_id: str = Field(description="Model id actually used, e.g. 'custom-4d5a80ac254fcd52'.")
    mode: ModeName = Field(description="Routing mode that was applied to this request.")
    language: str | None = Field(description="Normalised language hint sent upstream, or null.")
    route: RouteName = Field(description="Route chosen by the routing policy.")
    latency_ms: float = Field(description="Server-side processing time in milliseconds.")
    duration_ms: int = Field(description="Clip duration in milliseconds (from Hex or the WAV header).")


class ModeState(BaseModel):
    """Response for ``GET /api/mode`` and ``POST /api/mode``."""

    mode: ModeName


class ModeUpdate(BaseModel):
    """Body for ``POST /api/mode``; validated by the service for a uniform error shape."""

    mode: str
