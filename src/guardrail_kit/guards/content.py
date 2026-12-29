"""Simple request-level limits: size and forbidden topics."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ..core import Action, Context, Finding, GuardOutcome
from ..normalize import canonicalize


class MaxLengthGuard:
    """Rejects oversized input. Put it first: it bounds the work of later guards."""

    name = "max_length"

    def __init__(self, max_chars: int = 20_000) -> None:
        self.max_chars = max_chars

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        if len(text) <= self.max_chars:
            return GuardOutcome(text)
        message = f"{len(text)} characters exceeds the limit of {self.max_chars}"
        return GuardOutcome(text, (Finding(self.name, "too_long", Action.BLOCK, message),))


class TopicGuard:
    """Blocks text mentioning any keyword of a denied topic (whole words only)."""

    name = "topics"

    def __init__(self, deny: Mapping[str, Sequence[str]], action: str = "block") -> None:
        if not all(deny.values()):
            raise ValueError("every denied topic needs at least one keyword")
        self.action = Action[action.upper()]
        self._patterns = {
            topic: re.compile(rf"\b(?:{'|'.join(map(re.escape, words))})\b", re.IGNORECASE)
            for topic, words in deny.items()
        }

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        clean = canonicalize(text)
        findings = tuple(
            Finding(self.name, topic, self.action, f"Denied topic: {topic}")
            for topic, pattern in self._patterns.items()
            if pattern.search(clean)
        )
        return GuardOutcome(text, findings)
