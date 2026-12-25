"""Routing policy tests: pure functions, no network or audio."""

from __future__ import annotations

import pytest

from speech_router.routing import (
    INDIC_LANGUAGES,
    configured_candidates,
    decide_route,
    is_indic_language,
    model_label,
    normalize_language,
    select_candidates,
)


def test_indic_language_set_covers_the_expected_codes() -> None:
    expected = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "sd", "ta", "te"}
    assert expected <= INDIC_LANGUAGES
    assert {"brx", "doi", "ks", "kok", "mai", "mni", "sat", "ur"} <= INDIC_LANGUAGES
    assert "en" not in INDIC_LANGUAGES
    assert all(code == code.lower() for code in INDIC_LANGUAGES)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hi", "hi"),
        ("HI", "hi"),
        ("hi-IN", "hi"),
        ("hi_IN", "hi"),
        ("  te  ", "te"),
        ("Hindi", "hi"),
        ("telugu", "te"),
        ("EN-us", "en"),
        ("zh-Hans-CN", "zh"),
        ("", None),
        ("   ", None),
        (None, None),
    ],
)
def test_normalize_language(raw: str | None, expected: str | None) -> None:
    assert normalize_language(raw) == expected


@pytest.mark.parametrize("raw", ["not a language!", "hindi1", "x", "12", "en-", "हिंदी"])
def test_normalize_language_rejects_malformed_input(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_language(raw)


@pytest.mark.parametrize(
    ("mode", "language", "expected_route"),
    [
        # auto + Indic language -> SraVaani
        ("auto", "hi", "indic"),
        ("auto", "te", "indic"),
        ("auto", "bn", "indic"),
        ("auto", "ta", "indic"),
        ("auto", "ur", "indic"),
        # auto + English / other / missing -> Cohere
        ("auto", "en", "foreign"),
        ("auto", "fr", "foreign"),
        ("auto", "zh", "foreign"),
        ("auto", None, "foreign"),
        # explicit indic always forces SraVaani
        ("indic", "en", "indic"),
        ("indic", "fr", "indic"),
        ("indic", "hi", "indic"),
        ("indic", None, "indic"),
        # explicit foreign always forces Cohere
        ("foreign", "hi", "foreign"),
        ("foreign", "te", "foreign"),
        ("foreign", "en", "foreign"),
        ("foreign", None, "foreign"),
    ],
)
def test_decide_route(mode: str, language: str | None, expected_route: str) -> None:
    decision = decide_route(mode, language)
    assert decision.route == expected_route
    assert decision.mode == mode
    assert decision.language == language
    assert decision.reason


def test_decide_route_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        decide_route("klingon", "hi")


def test_custom_indic_language_set_is_respected() -> None:
    custom = frozenset({"en"})
    assert decide_route("auto", "en", indic_languages=custom).route == "indic"
    assert decide_route("auto", "hi", indic_languages=custom).route == "foreign"
    assert is_indic_language("en", custom)
    assert not is_indic_language(None, custom)


def test_configured_candidates_deduplicates_and_strips() -> None:
    assert configured_candidates("a", ("b", " a ", "", "c", "b")) == ["a", "b", "c"]
    assert configured_candidates("only") == ["only"]


def test_select_candidates_filters_only_when_availability_is_known() -> None:
    configured = ["cohere_transcribe", "cohere_transcribe_2_nano"]
    assert select_candidates(configured, None) == configured
    assert select_candidates(configured, ["cohere_transcribe"]) == ["cohere_transcribe"]
    assert select_candidates(configured, ["cohere_transcribe_2_nano"]) == ["cohere_transcribe_2_nano"]
    assert select_candidates(configured, ["parakeet_unified_en"]) == []
    assert select_candidates(configured, []) == []


def test_model_labels() -> None:
    assert model_label("indic", "custom-4d5a80ac254fcd52") == "SraVaani-Q8"
    assert model_label("foreign", "cohere_transcribe") == "Cohere Transcribe"
    assert model_label("foreign", "cohere_transcribe_2_nano") == "Cohere Transcribe 2 Nano"
    assert model_label("indic", "cohere_transcribe_2_nano") == "Cohere Transcribe 2 Nano"
    assert model_label("foreign", "some_other_model") == "some_other_model"
