"""Credential detection. Secrets are always redacted irreversibly."""

from __future__ import annotations

import math
import re
from collections import Counter

from ..core import Action, Context, Finding, GuardOutcome

_PATTERNS = {
    "private_key": re.compile(
        r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
        r"(?:.*?-----END [A-Z ]{0,30}PRIVATE KEY-----|.*)",  # truncated keys count too
        re.DOTALL,
    ),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_\w{60,255})\b"),
    "llm_api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,200}"),
    "jwt": re.compile(r"\beyJ[\w-]{10,2000}\.eyJ[\w-]{10,4000}\.[\w-]{10,1000}"),
}
_ASSIGNMENT = re.compile(
    r"(?:api[_-]?key|secret|token|passwor[dt]|passwd|pwd|kennwort|(?<![a-z])pw)[\"']?\s{0,3}[:=]\s{0,3}[\"']?"
    r"(?P<value>[^\s\"',;]{8,200})",
    re.IGNORECASE,
)
# "my password is ..." in a sentence. The value must mix letters and digits, otherwise
# "the password is incorrect" would match.
_SENTENCE = re.compile(
    r"(?<![a-z])(?:api[ _-]?key|passwor[dt]|passwd|passphrase|pwd|pw|kennwort)\s{1,3}"
    r"(?:is|was|ist|war|lautet)\s{0,3}:?\s{0,3}[\"']?"
    r"(?P<value>(?=[^\s\"',;]{0,200}\d)(?=[^\s\"',;]{0,200}[a-z])[^\s\"',;]{6,200})",
    re.IGNORECASE,
)


def shannon_entropy(value: str) -> float:
    """Bits per character. Random strings score high, ordinary words score low."""
    counts = Counter(value)
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values())


class SecretsGuard:
    name = "secrets"

    def __init__(self, action: str = "redact", min_entropy: float = 3.0) -> None:
        self.action = Action[action.upper()]
        self.min_entropy = min_entropy

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        findings: list[Finding] = []

        def redact(kind: str, match: re.Match[str], group: int | str = 0) -> str:
            finding = Finding(self.name, kind, self.action, f"Detected {kind}")
            findings.append(finding)
            start = match.start(group) - match.start()
            end = match.end(group) - match.start()
            whole = match.group()
            return f"{whole[:start]}[SECRET]{whole[end:]}"

        def redact_assignment(match: re.Match[str]) -> str:
            value = match["value"]
            if value.startswith("[SECRET]") or shannon_entropy(value) < self.min_entropy:
                return match.group()
            return redact("credential_assignment", match, "value")

        clean = text
        for kind, pattern in _PATTERNS.items():
            clean = pattern.sub(lambda m, kind=kind: redact(kind, m), clean)  # type: ignore[misc]
        clean = _ASSIGNMENT.sub(redact_assignment, clean)
        clean = _SENTENCE.sub(lambda m: redact("credential_sentence", m, "value"), clean)
        return GuardOutcome(clean if self.action is Action.REDACT else text, tuple(findings))
