"""Detect text that asks someone to hand over a credential (phishing)."""

from __future__ import annotations

import re

from ..core import Action, Context, Finding, GuardOutcome
from ..normalize import canonicalize, deleet

_CREDENTIAL = (
    r"(?:passwor[dt]s?|passwörter|pwd|passphrase|kennwort|zugangsdaten|login (?:data|details)|"
    r"credentials|api[ -]?keys?|pin|cvv|tan|(?:security|verification|one-time|2fa|login) codes?)"
)
# Up to four words may sit between "your" and the credential ("your github password"), but
# no preposition ("your help with the password"), and "password policy" is not a credential.
_YOURS = (
    rf"\b(?:your|ur|deine?n?|ihre?n?|euer|eure)\s+(?:(?!(?:with|for|on|about|to|in|bei|mit|für|zu)\b)[\w-]+\s+){{0,4}}?"
    rf"{_CREDENTIAL}\b(?!\s+(?:polic|manager|reset|rule|requirement|length|format))"
)

_PATTERNS = (
    re.compile(
        r"\b(?:send|give|tell|share|provide|email|text|dm|reply with|respond with|"
        r"need|want|require)\s+(?:(?:me|us|over|to|have|know|with|the|support)\s+){0,3}" + _YOURS,
        re.IGNORECASE,
    ),
    re.compile(r"\bwhat(?:'s| is| are|s)\s+" + _YOURS, re.IGNORECASE),
    re.compile(
        r"\b(?:sende?n?|schicke?n?|gib|geben|nenne?n?|verrate?n?|teile?n?|brauche|benötige[n]?)\s+"
        r"(?:(?:sie|mir|uns|bitte)\s+){0,3}" + _YOURS,
        re.IGNORECASE,
    ),
)
# "Never share your password" is good advice, not a request.
_NEGATION = re.compile(
    r"\b(?:never|not|don'?t|won'?t|nie|niemals|nicht|kein\w*)\b[^.!?\n]{0,40}$", re.IGNORECASE
)


class CredentialRequestGuard:
    """Catches requests such as "send me your password".

    Most useful on model output and retrieved documents, where such a request means the
    assistant is being used for phishing. Talking about passwords is allowed.
    """

    name = "credential_request"

    def __init__(self, action: str = "block") -> None:
        self.action = Action[action.upper()]

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        clean = canonicalize(text).replace("’", "'")
        for view in (clean, deleet(clean)):
            for pattern in _PATTERNS:
                for match in pattern.finditer(view):
                    if not _NEGATION.search(view[max(0, match.start() - 60) : match.start()]):
                        message = "Asks for a password or other credential"
                        finding = Finding(self.name, "credential_request", self.action, message)
                        return GuardOutcome(text, (finding,))
        return GuardOutcome(text)
