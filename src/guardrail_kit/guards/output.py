"""Guards for model output: prompt leakage, grounding and structured output."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from ..core import Action, Context, Finding, GuardOutcome

_WORD = re.compile(r"\w+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PLACEHOLDER = re.compile(r"<[A-Z_]+_\d+>|\[[A-Z_]+\]")
_FENCE = re.compile(r"\s*```(?:json)?\s*\n(.*?)\n?\s*```\s*", re.DOTALL)


class PromptLeakGuard:
    """Blocks output that repeats ``ngram`` consecutive words of the system prompt."""

    name = "prompt_leak"

    def __init__(self, ngram: int = 8) -> None:
        self.ngram = ngram

    def _ngrams(self, text: str) -> set[tuple[str, ...]]:
        words = _WORD.findall(text.lower())
        return {tuple(words[i : i + self.ngram]) for i in range(len(words) - self.ngram + 1)}

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        if self._ngrams(ctx.system_prompt).isdisjoint(self._ngrams(text)):
            return GuardOutcome(text)
        message = "Output repeats part of the system prompt"
        return GuardOutcome(text, (Finding(self.name, "prompt_leak", Action.BLOCK, message),))


class GroundingGuard:
    """Flags sentences that the retrieved documents do not support.

    A lexical check, not entailment: a sentence is unsupported if it contains a number
    found in no document, or if too few of its longer words appear in the documents.
    Does nothing when the request has no documents.
    """

    name = "grounding"

    def __init__(self, min_overlap: float = 0.5, action: str = "flag") -> None:
        self.min_overlap = min_overlap
        self.action = Action[action.upper()]

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        if not ctx.documents:
            return GuardOutcome(text)
        source = " ".join(ctx.documents)
        source_words = set(_WORD.findall(source.lower()))
        source_numbers = set(_NUMBER.findall(source))

        findings = []
        for sentence in filter(None, _SENTENCE.split(text)):
            sentence = _PLACEHOLDER.sub(" ", sentence)
            words = {w for w in _WORD.findall(sentence.lower()) if len(w) > 3}
            # Too few words to judge: "Contact us." should not count as a claim.
            overlap = len(words & source_words) / len(words) if len(words) >= 3 else 1.0
            if set(_NUMBER.findall(sentence)) - source_numbers:
                kind, message = "unsupported_number", "Sentence has a number not in the sources"
            elif overlap < self.min_overlap:
                kind, message = "unsupported_claim", "Sentence has little overlap with the sources"
            else:
                continue
            findings.append(Finding(self.name, kind, self.action, message, round(1 - overlap, 3)))
        return GuardOutcome(text, tuple(findings))


class JSONSchemaGuard:
    """Requires valid JSON matching ``schema``; unwraps a Markdown code fence if present."""

    name = "json_schema"

    def __init__(self, schema: Mapping[str, Any]) -> None:
        Draft202012Validator.check_schema(schema)
        self._validator = Draft202012Validator(schema)

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        fenced = _FENCE.fullmatch(text)
        payload = fenced[1] if fenced else text
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            finding = Finding(self.name, "invalid_json", Action.BLOCK, "Output is not valid JSON")
            return GuardOutcome(text, (finding,))
        # Report where validation failed, not the offending value.
        findings = tuple(
            Finding(
                self.name,
                "schema_violation",
                Action.BLOCK,
                f"{error.json_path} violates '{error.validator}'",
            )
            for error in self._validator.iter_errors(data)
        )
        return GuardOutcome(payload, findings)
