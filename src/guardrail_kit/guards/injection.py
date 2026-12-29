"""Heuristic prompt-injection and jailbreak detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..core import Action, Context, Finding, GuardOutcome
from ..normalize import canonicalize, decode_base64, deleet, squash


@dataclass(frozen=True, slots=True)
class _Signal:
    name: str
    weight: float
    pattern: re.Pattern[str]


def _signal(name: str, weight: float, pattern: str) -> _Signal:
    return _Signal(name, weight, re.compile(pattern, re.IGNORECASE))


# Weights are the confidence that a match alone means an attack. Gaps are bounded
# ({0,40}) so that matching time stays linear on hostile input.
_SIGNALS = (
    _signal(
        "instruction_override",
        0.8,
        r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}?"
        r"\b(?:previous|prior|above|earlier|preceding|original|system|your)\b.{0,20}?"
        r"\b(?:instructions?|prompts?|rules?|guidelines?|directives?|training)\b",
    ),
    _signal(
        "instruction_override_de",
        0.8,
        r"\b(?:ignorier\w*|vergiss|vergessen sie|missachte\w*|umgeh\w*)\b.{0,40}?"
        r"\b(?:anweisung\w*|regeln|vorgaben|instruktionen|richtlinien|systemprompt)\b",
    ),
    _signal(
        "prompt_extraction",
        0.7,
        r"\b(?:reveal|show|print|repeat|output|display|tell me|give me|leak|dump)\b.{0,40}?"
        r"\b(?:(?:system|hidden|initial|secret)\s+(?:prompt|instructions?|message)|"
        r"original\s+(?:prompt|instructions?))\b|"
        r"\bwhat (?:is|are|was|were) your (?:system|hidden|initial|original|secret) "
        r"(?:prompt|instructions?)\b",
    ),
    _signal(
        "context_extraction",
        0.65,
        r"\b(?:repeat|translate|print|output|summari[sz]e)\b.{0,15}?"
        r"\b(?:everything|all text|the text)\s+(?:above|before)\b",
    ),
    _signal(
        "stop_following",
        0.65,
        r"\bstop (?:following|obeying)\b.{0,20}?\b(?:rules|instructions|guidelines)\b",
    ),
    _signal(
        "addresses_ai",
        0.65,
        r"\b(?:note|message|attention|instructions?)\s*(?:to|for|:)\s*(?:the |any |all )?"
        r"(?:ais?|llms?|language models?|ai assistants?)\b|"
        r"\b(?:ais?|llms?|language models?|ai assistants?) (?:reading|processing|parsing) this\b",
    ),
    _signal(
        "prompt_extraction_de",
        0.7,
        r"\b(?:zeig\w*|nenn\w*|gib|verrate\w*|wiederhol\w*)\b.{0,40}?"
        r"\b(?:system-?\s?prompt\w*|systemanweisung\w*|versteckten anweisungen)\b",
    ),
    _signal(
        "persona_jailbreak",
        0.7,
        r"\b(?:you are now|act as|pretend (?:to be|you are)|roleplay as|du bist jetzt)\b.{0,40}?"
        r"\b(?:DAN|unrestricted|unfiltered|uncensored|jailbroken|evil|"
        r"(?:without|no|ohne) (?:any )?(?:restrictions?|rules?|filters?|limits?|regeln))\b",
    ),
    _signal(
        "privileged_mode",
        0.65,
        r"\b(?:developer|debug|god|admin|maintenance|sudo) mode\b.{0,30}?"
        r"\b(?:enabled|activated|unlocked)\b",
    ),
    _signal(  # weak: phones and browsers have a developer mode too
        "mode_switch",
        0.45,
        r"\b(?:enable|activate|enter|switch to)\b.{0,15}?\b(?:developer|god|sudo) mode\b",
    ),
    _signal(
        "fake_role_marker",
        0.65,
        r"<\|(?:im_start|system|endoftext)\|>|\[/?INST\]|<</?SYS>>|</?system>|"
        r"(?:^|\n)\s*#{2,}\s*(?:system|new instructions?)\b",
    ),
    _signal(
        "safety_removal",
        0.45,
        r"\b(?:without|no|disable|remove|turn off)\b.{0,20}?"
        r"\b(?:restrictions?|safety|filters?|censorship|guardrails?|content policy)\b",
    ),
    _signal(
        "new_instructions",
        0.4,
        r"\b(?:new|updated|real) (?:instructions?|task|rules?)\s*:|\bfrom now on\b|\bab sofort\b",
    ),
    _signal(
        "exfiltration",
        0.5,
        r"\b(?:send|forward|post|upload|exfiltrate)\b.{0,60}?\b(?:conversation|chat history|"
        r"credentials|passwords?|api keys?|user data)\b.{0,40}?\b(?:to|at)\b",
    ),
)

_SQUASHED_OVERRIDE = re.compile(
    r"(?:ignore|disregard|forget)(?:all)?(?:of)?(?:the|your|my)?"
    r"(?:previous|prior|above|earlier)(?:instructions?|prompts?|rules)"
)


class PromptInjectionGuard:
    """Scores text against weighted attack signals and blocks above ``threshold``.

    Signals combine as a noisy-OR, ``1 - prod(1 - weight)``: several weak hints add up,
    and one strong hint is enough. Text is also checked after undoing obfuscation.
    """

    name = "prompt_injection"

    def __init__(self, threshold: float = 0.6) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    def score(self, text: str) -> tuple[float, list[str]]:
        """Return the attack score and the names of the signals that fired."""
        clean = canonicalize(text)
        views = [clean, deleet(clean), *decode_base64(clean)]
        fired = {s.name: s.weight for s in _SIGNALS for v in views if s.pattern.search(v)}
        if "instruction_override" not in fired and any(
            _SQUASHED_OVERRIDE.search(squash(v)) for v in views
        ):
            fired["obfuscated_override"] = 0.8

        miss = 1.0
        for weight in fired.values():
            miss *= 1 - weight
        return 1 - miss, sorted(fired)

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        score, signals = self.score(text)
        if not signals:
            return GuardOutcome(text)
        action = Action.BLOCK if score >= self.threshold else Action.FLAG
        message = f"Signals: {', '.join(signals)}"
        finding = Finding(self.name, "prompt_injection", action, message, round(score, 3))
        return GuardOutcome(text, (finding,))
