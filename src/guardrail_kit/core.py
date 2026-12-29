"""Core types: actions, findings, guards and the pipeline that runs them."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

logger = logging.getLogger(__name__)


class Action(IntEnum):
    """What to do about a finding. Ordered, so the strictest action wins with ``max``."""

    ALLOW = 0
    FLAG = 1
    REDACT = 2
    BLOCK = 3


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing a guard noticed.

    Findings end up in logs and API responses, so ``message`` must never contain the
    sensitive value itself. ``span`` indexes into the text that the guard received.
    """

    guard: str
    kind: str
    action: Action
    message: str
    score: float = 1.0
    span: tuple[int, int] | None = None


class Vault:
    """Per-request mapping of placeholders to the values they replaced."""

    def __init__(self) -> None:
        self._value_by_token: dict[str, str] = {}
        self._token_by_value: dict[tuple[str, str], str] = {}
        self._counts: dict[str, int] = {}

    def store(self, kind: str, value: str) -> str:
        """Return a placeholder for ``value``; equal values share one placeholder."""
        key = (kind, value)
        if key not in self._token_by_value:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            token = f"<{kind.upper()}_{self._counts[kind]}>"
            self._token_by_value[key] = token
            self._value_by_token[token] = value
        return self._token_by_value[key]

    def restore(self, text: str) -> str:
        for token, value in self._value_by_token.items():
            text = text.replace(token, value)
        return text

    def __len__(self) -> int:
        return len(self._value_by_token)


@dataclass(frozen=True, slots=True)
class Context:
    """Request-scoped data that some guards need in addition to the text.

    With a ``vault``, PII is replaced by reversible placeholders. Without one,
    redaction is permanent.
    """

    system_prompt: str = ""
    documents: Sequence[str] = ()
    vault: Vault | None = None


@dataclass(frozen=True, slots=True)
class GuardOutcome:
    text: str
    findings: tuple[Finding, ...] = ()


class Guard(Protocol):
    """Anything with a name and a ``check`` method is a guard."""

    name: str

    def check(self, text: str, ctx: Context) -> GuardOutcome: ...


@dataclass(frozen=True, slots=True)
class Report:
    """Result of running a pipeline. ``text`` is empty when the request was blocked."""

    action: Action
    text: str
    findings: tuple[Finding, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.action is Action.BLOCK


class Pipeline:
    """Runs guards in order, passing each guard the previous guard's text.

    The first BLOCK stops the run. A guard that raises also blocks by default
    (fail closed): a crashing safety check must not become a bypass.
    """

    def __init__(self, guards: Sequence[Guard] = (), *, fail_closed: bool = True) -> None:
        self.guards = tuple(guards)
        self.fail_closed = fail_closed

    def run(self, text: str, ctx: Context | None = None) -> Report:
        ctx = ctx or Context()
        findings: list[Finding] = []
        timings: dict[str, float] = {}

        for guard in self.guards:
            start = time.perf_counter()
            try:
                outcome = guard.check(text, ctx)
            except Exception as exc:
                # Log only the type: exception messages can echo user input.
                logger.error("guard %s failed with %s", guard.name, type(exc).__name__)
                action = Action.BLOCK if self.fail_closed else Action.FLAG
                error = Finding(guard.name, "guard_error", action, "Guard failed to run")
                outcome = GuardOutcome(text, (error,))
            elapsed = (time.perf_counter() - start) * 1000
            timings[guard.name] = timings.get(guard.name, 0.0) + elapsed

            findings.extend(outcome.findings)
            text = outcome.text
            if any(f.action is Action.BLOCK for f in outcome.findings):
                return Report(Action.BLOCK, "", tuple(findings), timings)

        action = max((f.action for f in findings), default=Action.ALLOW)
        return Report(action, text, tuple(findings), timings)
