"""Pytest fixtures shared by the offline suite."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from speech_router.app import create_app  # noqa: E402
from speech_router.tests.helpers import make_pcm_wav, make_settings  # noqa: E402


@pytest.fixture
def wav_16k() -> bytes:
    """0.5 s, 16 kHz, mono, 16-bit PCM sine WAV: already in Hex's target format."""
    return make_pcm_wav(seconds=0.5)


@pytest.fixture
def wav_silence_16k() -> bytes:
    """0.25 s of 16 kHz mono 16-bit PCM silence."""
    return make_pcm_wav(seconds=0.25, amplitude=0.0)


@pytest.fixture
def wav_8k_stereo() -> bytes:
    """0.25 s, 8 kHz, stereo, 16-bit PCM WAV: needs ffmpeg conversion."""
    return make_pcm_wav(seconds=0.25, sample_rate=8000, channels=2)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """TestClient running in offline mock mode."""
    with TestClient(create_app(make_settings(tmp_path))) as test_client:
        yield test_client
