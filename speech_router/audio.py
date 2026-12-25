"""WAV inspection and ffmpeg conversion to 16 kHz mono 16-bit PCM WAV."""

from __future__ import annotations

import io
import subprocess
import wave
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import SpeechRouterError

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # bytes per sample => signed 16-bit PCM

_FFMPEG_HINT = (
    "Install ffmpeg and make sure it is on PATH, set AFFECTAR_SPEECH_FFMPEG, "
    "or upload 16 kHz mono 16-bit PCM WAV directly."
)


@dataclass(frozen=True)
class WavInfo:
    """Format details parsed from a WAV header."""

    channels: int
    sample_rate: int
    sample_width: int
    frames: int
    compression: str

    @property
    def duration_ms(self) -> int:
        """Clip duration in milliseconds, rounded to the nearest millisecond."""
        if self.sample_rate <= 0:
            return 0
        return int(round(self.frames * 1000 / self.sample_rate))


@dataclass(frozen=True)
class PreparedAudio:
    """Audio ready for Hex: 16 kHz mono 16-bit PCM WAV."""

    wav: bytes
    info: WavInfo
    converted: bool


def inspect_wav(data: bytes) -> WavInfo | None:
    """Return format details for a parseable PCM WAV, or ``None`` otherwise."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            return WavInfo(
                channels=reader.getnchannels(),
                sample_rate=reader.getframerate(),
                sample_width=reader.getsampwidth(),
                frames=reader.getnframes(),
                compression=reader.getcomptype(),
            )
    except (wave.Error, EOFError, OSError, ValueError):
        return None


def is_target_format(info: WavInfo | None) -> bool:
    """True when ``info`` already describes 16 kHz, mono, 16-bit PCM."""
    return (
        info is not None
        and info.channels == TARGET_CHANNELS
        and info.sample_rate == TARGET_SAMPLE_RATE
        and info.sample_width == TARGET_SAMPLE_WIDTH
        and info.compression == "NONE"
    )


def _stderr_excerpt(stderr: bytes | str | None, limit: int = 300) -> str:
    if not stderr:
        return ""
    text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, (bytes, bytearray)) else str(stderr)
    text = " ".join(text.replace("\x00", " ").split())
    return text[-limit:]


def _ffmpeg_command(ffmpeg_bin: str) -> list[str]:
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-map_metadata",
        "-1",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]


def prepare_wav(
    data: bytes,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout_s: float = 60.0,
    runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> PreparedAudio:
    """Return ``data`` as 16 kHz mono 16-bit PCM WAV, converting with ffmpeg if needed.

    Audio already in the target format is returned untouched (``converted=False``).
    ``runner`` exists for tests and defaults to :func:`subprocess.run`.

    Raises:
        SpeechRouterError: ``empty_audio`` / ``audio_conversion_failed`` (400),
            ``ffmpeg_unavailable`` (503) or ``audio_conversion_timeout`` (504).
    """
    if not data:
        raise SpeechRouterError("empty_audio", "The uploaded file is empty.", status_code=400)

    info = inspect_wav(data)
    if is_target_format(info):
        assert info is not None
        if info.frames == 0:
            raise SpeechRouterError(
                "empty_audio", "The uploaded WAV file contains no audio frames.", status_code=400
            )
        return PreparedAudio(wav=data, info=info, converted=False)

    run = runner or subprocess.run
    try:
        completed = run(
            _ffmpeg_command(ffmpeg_bin),
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SpeechRouterError(
            "ffmpeg_unavailable",
            f"ffmpeg executable {ffmpeg_bin!r} was not found, so this audio cannot be converted to 16 kHz mono PCM WAV.",
            status_code=503,
            hint=_FFMPEG_HINT,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SpeechRouterError(
            "audio_conversion_timeout",
            f"ffmpeg did not finish converting the audio within {timeout_s:g} seconds.",
            status_code=504,
            hint="Try a shorter clip or raise AFFECTAR_SPEECH_FFMPEG_TIMEOUT_SECONDS.",
        ) from exc
    except OSError as exc:
        raise SpeechRouterError(
            "ffmpeg_unavailable",
            f"Could not run ffmpeg ({ffmpeg_bin!r}): {exc}",
            status_code=503,
            hint=_FFMPEG_HINT,
        ) from exc

    if completed.returncode != 0:
        detail = _stderr_excerpt(completed.stderr)
        message = "ffmpeg could not convert the uploaded audio to 16 kHz mono PCM WAV."
        if detail:
            message = f"{message} ffmpeg: {detail}"
        raise SpeechRouterError(
            "audio_conversion_failed",
            message,
            status_code=400,
            hint=(
                "Upload a valid audio file (WAV, MP3, M4A, OGG, FLAC, WebM, ...) "
                "or 16 kHz mono 16-bit PCM WAV."
            ),
        )

    converted = completed.stdout or b""
    converted_info = inspect_wav(converted)
    if not is_target_format(converted_info):
        raise SpeechRouterError(
            "audio_conversion_failed",
            "ffmpeg reported success but did not produce a readable 16 kHz mono 16-bit PCM WAV.",
            status_code=400,
        )
    assert converted_info is not None
    if converted_info.frames == 0:
        raise SpeechRouterError(
            "empty_audio", "The uploaded audio contains no decodable samples.", status_code=400
        )
    return PreparedAudio(wav=converted, info=converted_info, converted=True)
