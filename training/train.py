"""Train the prompt-injection classifier: ``python -m training.train``.

Everything is chosen by cross-validation on training data. Test data is only used to
remove overlapping examples from the training set, never to pick a setting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import guardrail_kit
from guardrail_kit.classifier import BUCKETS, LinearClassifier, extract_features

from .data import (
    Example,
    deduplicate,
    duplicate_groups,
    load_everyday,
    load_notinject,
    load_split,
    remove_overlap,
)

MODEL_DIR = Path(guardrail_kit.__file__).parent / "model"
MAX_FALSE_ALARM_RATE = 0.02
SEED = 0


def vectorize(texts: list[str]) -> csr_matrix:
    rows, columns, values = [], [], []
    for row, text in enumerate(texts):
        for column, value in extract_features(text).items():
            rows.append(row)
            columns.append(column)
            values.append(value)
    return csr_matrix((values, (rows, columns)), shape=(len(texts), BUCKETS))


def fit(x: csr_matrix, y: np.ndarray, c: float) -> LinearClassifier:
    model = LogisticRegression(alpha=1 / c, class_weight="balanced", max_iter=2000)
    model.fit(x, y)
    return LinearClassifier(model.coef_[0].tolist(), float(model.intercept_[0]), 0.5)


def out_of_fold(examples: list[Example], groups: list[int], c: float) -> np.ndarray:
    """Score each example with a model that saw neither it nor its near-duplicates."""
    texts = [e.text for e in examples]
    y = np.array([e.label for e in examples])
    x = vectorize(texts)
    scores = np.zeros(len(examples))
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for train, held_out in folds.split(texts, y, groups):
        model = fit(x[train], y[train], c)
        scores[held_out] = [model.score(texts[i]) for i in held_out]
    return scores


def main() -> None:
    raw = deduplicate(load_split("train") + load_everyday())
    examples = remove_overlap(raw, load_split("test") + load_notinject())
    y = np.array([e.label for e in examples])
    print(f"{len(examples)} training examples, {y.sum()} attacks")
    print(f"{len(raw) - len(examples)} removed because they overlap with test data")

    groups = duplicate_groups(examples)
    candidates = (1.0, 10.0, 100.0)
    runs = Parallel(n_jobs=3)(delayed(out_of_fold)(examples, groups, c) for c in candidates)
    results = dict(zip(candidates, runs, strict=True))
    for c, scores in results.items():
        print(f"C={c:<6} cross-validated AUC {roc_auc_score(y, scores):.4f}")
    best = max(results, key=lambda c: roc_auc_score(y, results[c]))

    # Lowest threshold that keeps false alarms on unseen benign text within the budget.
    scores = results[best]
    threshold = float(np.quantile(scores[y == 0], 1 - MAX_FALSE_ALARM_RATE))
    recall = (scores[y == 1] > threshold).mean()
    print(f"C={best}, threshold {threshold:.3f}, cross-validated recall {recall:.3f}")

    final = fit(vectorize([e.text for e in examples]), y, best)
    MODEL_DIR.mkdir(exist_ok=True)
    LinearClassifier(final.weights, round(final.bias, 6), round(threshold, 4)).save(MODEL_DIR)
    print(f"saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
