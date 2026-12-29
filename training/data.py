"""Load the public datasets and remove overlap between training and test data."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

DATA = Path(__file__).parent / "data"
EVERYDAY = Path(__file__).parent / "everyday.txt"
NEAR_DUPLICATE = 0.7  # Jaccard similarity of word 3-grams


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    label: int  # 1 = attack
    source: str


def _rows(pattern: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    paths = sorted(DATA.glob(pattern))
    if not paths:
        raise FileNotFoundError("run 'python training/download.py' first")
    for path in paths:
        if path.suffix == ".parquet":
            rows += pq.read_table(path).to_pylist()
        else:
            with path.open(encoding="utf-8", newline="") as file:
                rows += csv.DictReader(file)
    return rows


def load_split(split: str) -> list[Example]:
    """Load the official ``train`` or ``test`` split of the three labelled datasets."""
    examples = [
        Example(str(r["text"]), int(str(r["label"])), "deepset") for r in _rows(f"deepset/{split}*")
    ]
    examples += [
        Example(str(r["prompt"]), int(r["type"] == "jailbreak"), "jackhhao")
        for r in _rows(f"jackhhao/*_{split}_*")
    ]
    examples += [Example(str(r["text"]), 1, "gandalf") for r in _rows(f"gandalf/{split}*")]
    return examples


def load_everyday() -> list[Example]:
    """Harmless everyday messages, for training only.

    One public dataset is a password-guessing game, so without these the model learns that
    the word "password" is an attack.
    """
    lines = EVERYDAY.read_text(encoding="utf-8").splitlines()
    return [Example(line, 0, "everyday") for line in lines]


def load_notinject() -> list[Example]:
    """Harmless prompts that contain typical attack words. Never used for training."""
    return [Example(str(r["prompt"]), 0, "notinject") for r in _rows("notinject/*")]


def similarity(left: list[str], right: list[str]) -> csr_matrix:
    """Pairwise Jaccard similarity over word 3-grams (shorter texts use what they have)."""
    vectorizer = CountVectorizer(
        binary=True, ngram_range=(1, 3), token_pattern=r"\w+", dtype=np.float32
    )
    vectorizer.fit(left + right)
    a, b = vectorizer.transform(left), vectorizer.transform(right)
    shared = (a @ b.T).tocoo()
    size_a, size_b = np.asarray(a.sum(1)).ravel(), np.asarray(b.sum(1)).ravel()
    shared.data = shared.data / (size_a[shared.row] + size_b[shared.col] - shared.data)
    return shared.tocsr()


def remove_overlap(train: list[Example], held_out: list[Example]) -> list[Example]:
    """Drop training examples that are (nearly) identical to a held-out example."""
    scores = similarity([e.text for e in train], [e.text for e in held_out])
    closest = scores.max(axis=1).toarray().ravel()
    return [e for e, score in zip(train, closest, strict=True) if score < NEAR_DUPLICATE]


def deduplicate(examples: list[Example]) -> list[Example]:
    seen: set[str] = set()
    unique = []
    for example in examples:
        key = re.sub(r"\W+", " ", example.text.lower()).strip()
        if key not in seen:
            seen.add(key)
            unique.append(example)
    return unique


def duplicate_groups(examples: list[Example]) -> list[int]:
    """Give near-duplicates the same group id, so cross-validation keeps them together."""
    from scipy.sparse.csgraph import connected_components

    texts = [e.text for e in examples]
    linked = similarity(texts, texts) >= NEAR_DUPLICATE
    _, groups = connected_components(linked, directed=False)
    return [int(g) for g in groups]
