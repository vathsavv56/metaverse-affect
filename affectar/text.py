"""Lightweight text emotion model: TF-IDF + multinomial logistic regression.

Exports as a compact JS object so the browser can score transcripts locally
without downloading a transformer. Tokenisation is whitespace/punctuation
based and mirrors scikit-learn's default token pattern closely enough for a demo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .constants import EMOTIONS, GOEMOTIONS_TO_GROUP
from .models import fit_temperature, softmax

TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def clean_speaker(text: str) -> str:
    """MELD marks unnamed speakers as 'X' or 'X Y'; strip those prefixes."""
    return re.sub(r"^(?:[A-Za-z]+(?:\s+[A-Za-z]+)?):\s*", "", str(text)).strip()


@dataclass
class LinearTextModel:
    classes: list[str]
    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    temperature: float = 1.0

    def logits(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return np.asarray(self.clf.decision_function(X), dtype=np.float64)

    def predict_proba(self, texts: list[str], calibrated: bool = True) -> np.ndarray:
        return softmax(self.logits(texts), self.temperature if calibrated else 1.0)

    def fit_temperature(self, texts: list[str], y: np.ndarray) -> float:
        self.temperature = fit_temperature(self.logits(texts), y)
        return self.temperature

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "classes": self.classes,
            "vocabulary": {str(k): int(v) for k, v in self.vectorizer.vocabulary_.items()},
            "idf": self.vectorizer.idf_.tolist(),
            "coef": self.clf.coef_.tolist(),
            "intercept": self.clf.intercept_.tolist(),
            "temperature": float(self.temperature),
        }), encoding="utf-8")

    def save_js(self, path: str | Path, var_name: str = "TEXT_MODEL_GOEMOTIONS") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classes": self.classes,
            "vocab": {str(k): int(v) for k, v in self.vectorizer.vocabulary_.items()},
            "idf": [round(float(x), 4) for x in self.vectorizer.idf_],
            "coef": [[round(float(v), 5) for v in row] for row in self.clf.coef_],
            "intercept": [round(float(v), 5) for v in self.clf.intercept_],
            "temperature": round(float(self.temperature), 4),
            "norm": "l2",
        }
        Path(path).write_text(f"window.{var_name}={json.dumps(payload, separators=(',', ':'))};\n", encoding="utf-8")


def load_goemotions_tsv(path: str | Path) -> tuple[list[str], np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        text, raw = parts[0], parts[1].strip()
        groups: list[str] = []
        for tok in raw.split(","):
            if tok.strip().isdigit():
                groups.append(GOEMOTIONS_TO_GROUP.get(int(tok), "neutral"))
        if not groups:
            label = "neutral"
        else:
            # majority group, ties resolved by first occurrence
            counts: dict[str, int] = {}
            for g in groups:
                counts[g] = counts.get(g, 0) + 1
            label = max(counts, key=lambda g: (counts[g], -groups.index(g)))
        texts.append(text)
        labels.append(EMOTIONS.index(label))
    return texts, np.asarray(labels, dtype=np.int64)


def fit_linear_text(train_texts: list[str], y_train: np.ndarray, max_features: int = 30000,
                    C: float = 4.0, seed: int = 0) -> LinearTextModel:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True,
                          min_df=2, token_pattern=r"(?u)\b\w[\w']+\b|[^\w\s]", lowercase=True)
    X = vec.fit_transform([clean_speaker(t) for t in train_texts])
    clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs", random_state=seed)
    clf.fit(X, y_train)
    return LinearTextModel(classes=list(EMOTIONS), vectorizer=vec, clf=clf)
