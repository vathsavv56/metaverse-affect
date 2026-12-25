"""Deterministic offline provider used for tests and frontend development."""

from __future__ import annotations

from dataclasses import dataclass

from .routing import Route

MOCK_FOREIGN_TRANSCRIPT = "Hello, this is a mock transcription from the speech router."
MOCK_HINDI_TRANSCRIPT = "नमस्ते, यह स्पीच राउटर का परीक्षण है।"
MOCK_TELUGU_TRANSCRIPT = "నమస్తే, ఇది స్పీచ్ రౌటర్ పరీక్ష."

MOCK_INDIC_MODEL_ID = "mock-indic"
MOCK_FOREIGN_MODEL_ID = "mock-foreign"
MOCK_INDIC_MODEL_LABEL = "Mock SraVaani"
MOCK_FOREIGN_MODEL_LABEL = "Mock Cohere"


@dataclass(frozen=True)
class MockTranscript:
    """Result of a mock transcription."""

    transcript: str
    model: str
    model_id: str
    duration_ms: int


def mock_transcribe(*, route: Route, language: str | None, duration_ms: int) -> MockTranscript:
    """Return a fixed transcript for the route/language pair.

    Indic route: Telugu sample for ``te``; Hindi sample for ``hi`` and for any
    other or missing language. Foreign route: English sample.
    ``duration_ms`` is taken from the (prepared) WAV so tests can see that the
    real audio was parsed.
    """
    if route == "indic":
        transcript = MOCK_TELUGU_TRANSCRIPT if language == "te" else MOCK_HINDI_TRANSCRIPT
        return MockTranscript(transcript, MOCK_INDIC_MODEL_LABEL, MOCK_INDIC_MODEL_ID, int(duration_ms))
    return MockTranscript(
        MOCK_FOREIGN_TRANSCRIPT, MOCK_FOREIGN_MODEL_LABEL, MOCK_FOREIGN_MODEL_ID, int(duration_ms)
    )
