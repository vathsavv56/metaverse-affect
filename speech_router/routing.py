"""Language normalisation and route/model selection policy.

Routing policy
--------------
* ``mode="indic"``   -> always SraVaani (Indic route).
* ``mode="foreign"`` -> always Cohere (foreign route).
* ``mode="auto"``    -> Indic language hint -> SraVaani, anything else
  (including ``en`` and a missing hint) -> Cohere.

This module is pure Python (no FastAPI / requests imports) so it can be unit
tested in isolation.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

Route = Literal["indic", "foreign"]
Mode = Literal["auto", "indic", "foreign"]

VALID_MODES: tuple[str, ...] = ("auto", "indic", "foreign")
VALID_PROVIDERS: tuple[str, ...] = ("auto", "hex", "mock")
ROUTES: tuple[Route, ...] = ("indic", "foreign")

#: Language codes routed to SraVaani by ``mode="auto"``. These are the 22
#: languages of the Eighth Schedule of the Indian Constitution. Override with
#: the ``HEX_INDIC_LANGUAGES`` environment variable if your model differs.
INDIC_LANGUAGES: frozenset[str] = frozenset(
    {
        "as",  # Assamese
        "bn",  # Bengali
        "brx",  # Bodo
        "doi",  # Dogri
        "gu",  # Gujarati
        "hi",  # Hindi
        "kn",  # Kannada
        "kok",  # Konkani
        "ks",  # Kashmiri
        "mai",  # Maithili
        "ml",  # Malayalam
        "mni",  # Manipuri
        "mr",  # Marathi
        "ne",  # Nepali
        "or",  # Odia
        "pa",  # Punjabi
        "sa",  # Sanskrit
        "sat",  # Santali
        "sd",  # Sindhi
        "ta",  # Tamil
        "te",  # Telugu
        "ur",  # Urdu
    }
)

#: Common English language names accepted as hints (normalised to ISO codes).
LANGUAGE_ALIASES: dict[str, str] = {
    "assamese": "as",
    "bengali": "bn",
    "bangla": "bn",
    "bodo": "brx",
    "dogri": "doi",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "kashmiri": "ks",
    "konkani": "kok",
    "maithili": "mai",
    "malayalam": "ml",
    "manipuri": "mni",
    "meitei": "mni",
    "marathi": "mr",
    "nepali": "ne",
    "odia": "or",
    "oriya": "or",
    "punjabi": "pa",
    "panjabi": "pa",
    "sanskrit": "sa",
    "santali": "sat",
    "sindhi": "sd",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
    "english": "en",
}

#: Friendly labels for well-known Hex model ids.
MODEL_LABELS: dict[str, str] = {
    "cohere_transcribe": "Cohere Transcribe",
    "cohere_transcribe_2_nano": "Cohere Transcribe 2 Nano",
    "cohere_transcribe_2": "Cohere Transcribe 2",
}

#: Characters allowed in an explicit ``model`` override.
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

#: BCP-47-ish language tag: 2-3 letter primary subtag plus optional subtags.
_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")


def normalize_language(raw: str | None) -> str | None:
    """Normalise a language hint to a lowercase primary subtag.

    ``"hi-IN"`` / ``"hi_IN"`` / ``"Hindi"`` all become ``"hi"``. Blank input
    returns ``None``; malformed input raises :class:`ValueError`.
    """
    if raw is None:
        return None
    text = raw.strip().lower().replace("_", "-")
    if not text:
        return None
    if text in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[text]
    if not _LANGUAGE_RE.match(text):
        raise ValueError(
            f"Invalid language hint {raw!r}; expected an ISO 639 code such as 'hi', 'te', 'hi-IN' or 'en'."
        )
    return text.split("-", 1)[0]


def is_indic_language(code: str | None, indic_languages: Collection[str] = INDIC_LANGUAGES) -> bool:
    """Return True when ``code`` (already normalised) is in the Indic set."""
    return code is not None and code in indic_languages


@dataclass(frozen=True)
class RouteDecision:
    """Result of applying the routing policy to one request."""

    route: Route
    mode: str
    language: str | None
    reason: str


def decide_route(
    mode: str,
    language: str | None,
    *,
    indic_languages: Collection[str] = INDIC_LANGUAGES,
) -> RouteDecision:
    """Decide whether a request goes to the Indic (SraVaani) or foreign (Cohere) route.

    ``language`` must already be normalised (see :func:`normalize_language`).
    Raises :class:`ValueError` for an unknown mode.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of: {', '.join(VALID_MODES)}.")

    if mode == "indic":
        return RouteDecision("indic", mode, language, "mode=indic selects the SraVaani (Indic) route")
    if mode == "foreign":
        return RouteDecision("foreign", mode, language, "mode=foreign selects the Cohere (foreign) route")

    if is_indic_language(language, indic_languages):
        reason = f"language '{language}' is an Indic language, so auto mode selects SraVaani"
        return RouteDecision("indic", mode, language, reason)
    if language is None:
        reason = "no language hint was supplied, so auto mode defaults to the foreign route"
        return RouteDecision("foreign", mode, language, reason)
    reason = f"language '{language}' is not an Indic language, so auto mode selects Cohere"
    return RouteDecision("foreign", mode, language, reason)


def model_label(route: Route, model_id: str) -> str:
    """Return a human-friendly label for a Hex model id."""
    if model_id in MODEL_LABELS:
        return MODEL_LABELS[model_id]
    if route == "indic" and model_id.startswith("custom-"):
        return "SraVaani-Q8"
    return model_id


def configured_candidates(primary: str, fallbacks: Sequence[str] = ()) -> list[str]:
    """Return ``primary`` followed by ``fallbacks``, de-duplicated, order preserved."""
    ordered: list[str] = []
    for model_id in (primary, *fallbacks):
        candidate = model_id.strip()
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return ordered


def select_candidates(configured: Sequence[str], available: Collection[str] | None) -> list[str]:
    """Keep only installed models when availability is known.

    ``available=None`` means availability could not be determined, so every
    configured candidate is returned for the caller to try in order.
    """
    if available is None:
        return list(configured)
    installed = set(available)
    return [model_id for model_id in configured if model_id in installed]
