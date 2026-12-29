"""PII detection with checksum validation and reversible redaction."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Iterator, Sequence

from ..core import Action, Context, Finding, GuardOutcome

Span = tuple[int, int]

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}")
_IBAN_START = re.compile(r"\b[A-Z]{2}\d{2}(?= ?[A-Z0-9])")
_CARD = re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?!\d)")
_IPV4 = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?!\.?\d)")
_PHONE = re.compile(
    r"(?<![\w+])(?:\+|00)[1-9](?:[ ()/.-]{0,2}\d){7,14}(?!\d)"  # international
    r"|(?<![\w+.-])0[1-9]\d{1,3}[ /-]\d(?:[ -]?\d){4,9}(?!\d)"  # German national
    r"|(?<![\w+.-])(?:\(\d{3}\) ?|\d{3}[.-])\d{3}[.-]\d{4}(?!\d)"  # North American
)

_IBAN_LENGTHS = {
    "AT": 20, "BE": 16, "CH": 21, "CZ": 24, "DE": 22, "DK": 18, "ES": 24, "FI": 18,
    "FR": 27, "GB": 22, "IE": 22, "IT": 27, "LU": 20, "NL": 18, "NO": 15, "PL": 28,
    "PT": 25, "SE": 24,
}  # fmt: skip


def luhn_valid(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    doubled = (sum(divmod(d * 2, 10)) for d in digits[-2::-2])
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


def iban_valid(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1


def _emails(text: str) -> Iterator[Span]:
    return (m.span() for m in _EMAIL.finditer(text))


def _phones(text: str) -> Iterator[Span]:
    return (m.span() for m in _PHONE.finditer(text))


def _cards(text: str) -> Iterator[Span]:
    return (m.span() for m in _CARD.finditer(text) if luhn_valid(m.group()))


def _ipv4(text: str) -> Iterator[Span]:
    for match in _IPV4.finditer(text):
        try:
            ipaddress.IPv4Address(match.group())
        except ValueError:
            continue
        yield match.span()


def _ibans(text: str) -> Iterator[Span]:
    """Read exactly as many characters as the country's IBAN length, then verify mod 97."""
    for match in _IBAN_START.finditer(text):
        length = _IBAN_LENGTHS.get(match.group()[:2])
        if length is None:
            continue
        compact, end = "", match.start()
        while end < len(text) and len(compact) < length:
            if text[end] != " ":
                compact += text[end]
            end += 1
        well_formed = len(compact) == length and re.fullmatch(r"[A-Z0-9]+", compact)
        if well_formed and iban_valid(compact):
            yield match.start(), end


# Order is priority: where detections overlap, the earlier and more specific one wins.
_DETECTORS: dict[str, Callable[[str], Iterator[Span]]] = {
    "email": _emails,
    "iban": _ibans,
    "credit_card": _cards,
    "ip_address": _ipv4,
    "phone": _phones,
}


class PIIGuard:
    """Finds personal data and redacts it (or blocks, or only flags)."""

    name = "pii"

    def __init__(self, entities: Sequence[str] | None = None, action: str = "redact") -> None:
        unknown = set(entities or ()) - _DETECTORS.keys()
        if unknown:
            raise ValueError(f"unknown PII entities: {sorted(unknown)}")
        self.entities = [e for e in _DETECTORS if entities is None or e in entities]
        self.action = Action[action.upper()]

    def detect(self, text: str) -> list[tuple[str, Span]]:
        """Return non-overlapping (kind, span) pairs in text order."""
        taken: list[tuple[str, Span]] = []
        for kind in self.entities:
            for start, end in _DETECTORS[kind](text):
                if all(end <= s or start >= e for _, (s, e) in taken):
                    taken.append((kind, (start, end)))
        return sorted(taken, key=lambda item: item[1])

    def check(self, text: str, ctx: Context) -> GuardOutcome:
        hits = self.detect(text)
        findings = tuple(
            Finding(self.name, kind, self.action, f"Detected {kind}", span=span)
            for kind, span in hits
        )
        if self.action is not Action.REDACT:
            return GuardOutcome(text, findings)

        parts, cursor = [], 0
        for kind, (start, end) in hits:
            value = text[start:end]
            token = ctx.vault.store(kind, value) if ctx.vault is not None else f"[{kind.upper()}]"
            parts += [text[cursor:start], token]
            cursor = end
        return GuardOutcome("".join([*parts, text[cursor:]]), findings)
