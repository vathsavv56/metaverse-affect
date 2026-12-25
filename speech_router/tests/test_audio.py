"""Audio preparation tests: WAV inspection and ffmpeg conversion (mocked + optional real ffmpeg)."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import pytest

from speech_router.audio import (
    TARGET_SAMPLE_RATE,
    inspect_wav,
    is_target_format,
    prepare_wav,
)
from speech_router.errors import SpeechRouterError

from .helpers import make_pcm_wav


def test_inspect_wav_reads_target_format(wav_16k: bytes) -> None:
    info = inspect_wav(wav_16k)
    assert info is not None
    assert (info.channels, info.sample_rate, info.sample_width, info.compression) == (1, 16000, 2, "NONE")
    assert info.frames == 8000
    assert info.duration_ms == 500
    assert is_target_format(info)


def test_inspect_wav_returns_none_for_non_wav() -> None:
    assert inspect_wav(b"") is None
    assert inspect_wav(b"RIFF") is None
    assert inspect_wav(b"not a wav file at all, just some bytes") is None
    assert inspect_wav(b"RIFF\x24\x00\x00\x00WAVEfmt truncated") is None


def test_target_wav_passes_through_untouched(wav_16k: bytes) -> None:
    prepared = prepare_wav(wav_16k)  # no ffmpeg needed
    assert prepared.converted is False
    assert prepared.wav == wav_16k
    assert prepared.info.duration_ms == 500


def test_silence_wav_is_accepted(wav_silence_16k: bytes) -> None:
    prepared = prepare_wav(wav_silence_16k)
    assert prepared.converted is False
    assert prepared.info.duration_ms == 250


def test_empty_upload_is_rejected() -> None:
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(b"")
    assert excinfo.value.code == "empty_audio"
    assert excinfo.value.status_code == 400


def test_zero_frame_target_wav_is_rejected() -> None:
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(make_pcm_wav(seconds=0))
    assert excinfo.value.code == "empty_audio"
    assert excinfo.value.status_code == 400


def test_non_target_wav_is_converted_through_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes, wav_16k: bytes
) -> None:
    calls: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls["cmd"] = cmd
        calls.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout=wav_16k, stderr=b"")

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    prepared = prepare_wav(wav_8k_stereo, ffmpeg_bin="ffmpeg-test", timeout_s=12.0)

    assert prepared.converted is True
    assert prepared.wav == wav_16k
    assert prepared.info.duration_ms == 500
    assert calls["input"] == wav_8k_stereo
    assert calls["timeout"] == 12.0
    assert calls["check"] is False
    cmd = calls["cmd"]
    assert cmd[0] == "ffmpeg-test"
    assert cmd[-1] == "pipe:1"
    for flag, value in (
        ("-ac", "1"),
        ("-ar", str(TARGET_SAMPLE_RATE)),
        ("-c:a", "pcm_s16le"),
        ("-f", "wav"),
    ):
        assert flag in cmd
        assert cmd[cmd.index(flag) + 1] == value
    assert cmd[cmd.index("-i") + 1] == "pipe:0"


def test_ffmpeg_failure_reports_clear_error(
    monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            cmd, 1, stdout=b"", stderr=b"clip.mp3: Invalid data found when processing input\n"
        )

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(wav_8k_stereo)
    error = excinfo.value
    assert error.code == "audio_conversion_failed"
    assert error.status_code == 400
    assert "Invalid data found" in error.message
    assert error.hint and "WAV" in error.hint


def test_missing_ffmpeg_reports_setup_hint(monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(wav_8k_stereo, ffmpeg_bin="ffmpeg-missing")
    error = excinfo.value
    assert error.code == "ffmpeg_unavailable"
    assert error.status_code == 503
    assert "ffmpeg-missing" in error.message
    assert error.hint and "ffmpeg" in error.hint


def test_ffmpeg_timeout_reports_504(monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(wav_8k_stereo, timeout_s=3.5)
    assert excinfo.value.code == "audio_conversion_timeout"
    assert excinfo.value.status_code == 504


def test_garbage_from_ffmpeg_is_rejected(monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 0, stdout=b"not a wav", stderr=b"")

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(wav_8k_stereo)
    assert excinfo.value.code == "audio_conversion_failed"
    assert excinfo.value.status_code == 400


def test_corrupt_input_fails_even_if_ffmpeg_returns_no_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        # ffmpeg "succeeds" with a zero-frame WAV for empty output
        return subprocess.CompletedProcess(cmd, 0, stdout=make_pcm_wav(seconds=0), stderr=b"")

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(b"definitely not audio")
    assert excinfo.value.code == "empty_audio"
    assert excinfo.value.status_code == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="real ffmpeg is not installed")
def test_real_ffmpeg_converts_8k_stereo_to_16k_mono(wav_8k_stereo: bytes) -> None:
    prepared = prepare_wav(wav_8k_stereo, timeout_s=30.0)
    assert prepared.converted is True
    info = inspect_wav(prepared.wav)
    assert info is not None and is_target_format(info)
    assert info.frames == 4000  # 0.25 s at 16 kHz
    assert info.duration_ms == 250


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="real ffmpeg is not installed")
def test_real_ffmpeg_rejects_garbage_input() -> None:
    with pytest.raises(SpeechRouterError) as excinfo:
        prepare_wav(b"this is definitely not audio", timeout_s=30.0)
    assert excinfo.value.code == "audio_conversion_failed"
    assert excinfo.value.status_code == 400
