"""Shared label spaces and mappings (seven Ekman-style labels everywhere)."""

from __future__ import annotations

EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
EMOTION_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(EMOTIONS)}
NUM_CLASSES: int = len(EMOTIONS)

# GoEmotions 27 fine-grained labels -> our seven labels (official Ekman grouping + neutral).
GOEMOTIONS_EKMAN: dict[str, list[str]] = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": [
        "joy", "amusement", "approval", "excitement", "gratitude", "love",
        "optimism", "relief", "pride", "admiration", "desire", "caring",
    ],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
}

GOEMOTIONS_LABELS: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
GOEMOTIONS_TO_GROUP: dict[int, str] = {
    i: group
    for group, names in GOEMOTIONS_EKMAN.items()
    for i, name in enumerate(GOEMOTIONS_LABELS)
    if name in names
}
GOEMOTIONS_TO_GROUP[GOEMOTIONS_LABELS.index("neutral")] = "neutral"

# RAVDESS emotion token -> label (02 = calm is dropped, as recommended in the spec).
RAVDESS_EMOTIONS: dict[str, str] = {
    "01": "neutral",   # not present in the speech set, kept for completeness
    "03": "joy",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# Indices of MediaPipe's 52 blendshapes that are driven mainly by speech.
# Source order: MediaPipe Face Landmarker blendshape categories.
BLENDSHAPE_NAMES: list[str] = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
]
SPEECH_DRIVEN_NAMES: set[str] = {
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthDimpleLeft",
    "mouthDimpleRight",
}
SPEECH_SAFE_IDX: list[int] = [
    i for i, name in enumerate(BLENDSHAPE_NAMES) if name not in SPEECH_DRIVEN_NAMES
]
SPEECH_DRIVEN_IDX: list[int] = [
    i for i, name in enumerate(BLENDSHAPE_NAMES) if name in SPEECH_DRIVEN_NAMES
]
SPEECH_SAFE_NAMES: list[str] = [BLENDSHAPE_NAMES[i] for i in SPEECH_SAFE_IDX]

# Regions used for synthetic occlusion dropout during training (G3).
EYE_REGION_IDX: list[int] = [
    i for i, n in enumerate(BLENDSHAPE_NAMES)
    if any(k in n for k in ("eye", "brow", "cheekSquint"))
]
MOUTH_REGION_IDX: list[int] = [
    i for i, n in enumerate(BLENDSHAPE_NAMES) if n.startswith("mouth") or n.startswith("jaw")
]

# Indic language codes routed to SraVaani in auto mode.
INDIC_LANGS: set[str] = {
    "as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "sd", "ta", "te",
    "kok", "mai", "bho", "raj", "hne", "cg", "doi", "sat", "brx", "ks", "mni",
}
