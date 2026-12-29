"""A small linear text classifier that runs without machine-learning dependencies.

Training (``training/train.py``) imports ``extract_features`` from here, so the features
used in training and in production cannot drift apart.
"""

from __future__ import annotations

import json
import math
import re
import sys
import zlib
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from .normalize import canonicalize

BUCKETS = 2**16
WINDOW_WORDS = 200
WINDOW_STEP = 150

_TOKEN = re.compile(r"\w{1,40}|[^\w\s]")


def extract_features(text: str) -> dict[int, float]:
    """Hash word 1-2-grams and character 3-5-grams into an L2-normalised sparse vector."""
    tokens = _TOKEN.findall(canonicalize(text).lower())
    names = {f"w:{token}" for token in tokens}
    names.update(f"b:{a} {b}" for a, b in pairwise(tokens))
    for token in set(tokens):
        padded = f" {token} "
        for size in (3, 4, 5):
            names.update(f"c:{padded[i : i + size]}" for i in range(len(padded) - size + 1))
    buckets = {zlib.crc32(name.encode()) % BUCKETS for name in names}
    if not buckets:
        return {}
    value = 1 / math.sqrt(len(buckets))
    return dict.fromkeys(buckets, value)


def windows(text: str) -> Iterator[str]:
    """Split long text into overlapping parts, so padding cannot dilute an attack."""
    words = text.split()
    for start in range(0, max(len(words) - (WINDOW_WORDS - WINDOW_STEP), 1), WINDOW_STEP):
        yield " ".join(words[start : start + WINDOW_WORDS])


@dataclass(frozen=True, slots=True)
class LinearClassifier:
    """Logistic regression over hashed features."""

    weights: Sequence[float]
    bias: float
    threshold: float

    def score(self, text: str) -> float:
        """Return the attack probability of the most suspicious window."""
        return max(self._score_window(window) for window in windows(text))

    def _score_window(self, text: str) -> float:
        features = extract_features(text)
        logit = self.bias + sum(self.weights[i] * value for i, value in features.items())
        return 1 / (1 + math.exp(-max(-60.0, min(60.0, logit))))

    def save(self, directory: Path) -> None:
        weights = array("f", self.weights)
        if sys.byteorder == "big":
            weights.byteswap()
        (directory / "injection.weights").write_bytes(weights.tobytes())
        meta = {"bias": self.bias, "threshold": self.threshold}
        text = json.dumps(meta, indent=2) + "\n"
        (directory / "injection.json").write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, directory: Path) -> LinearClassifier:
        weights = array("f")
        weights.frombytes((directory / "injection.weights").read_bytes())
        if sys.byteorder == "big":
            weights.byteswap()
        if len(weights) != BUCKETS:
            raise ValueError("model file does not match this version of the code")
        meta = json.loads((directory / "injection.json").read_text(encoding="utf-8"))
        return cls(weights, meta["bias"], meta["threshold"])
