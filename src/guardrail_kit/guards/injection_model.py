"""Prompt-injection detection with a trained classifier."""

from __future__ import annotations

from pathlib import Path

from ..classifier import LinearClassifier
from ..core import Action, Context, Finding, GuardOutcome

_MODEL_DIR = Path(__file__).parents[1] / "model"


class InjectionModelGuard:
    """Second layer behind ``prompt_injection``: catches wording that no rule describes.

    ``threshold`` defaults to the value chosen during training.
    """

    name = "injection_model"

    def __init__(self, threshold: float | None = None, action: str = "block") -> None:
        if threshold is not None and not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.action = Action[action.upper()]
        self._model = LinearClassifier.load(_MODEL_DIR)
        self.threshold = self._model.threshold if threshold is None else threshold

    def score(self, text: str) -> float:
        return self._model.score(text)

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        score = self.score(text)
        if score < self.threshold:
            return GuardOutcome(text)
        message = "Classifier rates this as a likely attack"
        finding = Finding(self.name, "prompt_injection", self.action, message, round(score, 3))
        return GuardOutcome(text, (finding,))
