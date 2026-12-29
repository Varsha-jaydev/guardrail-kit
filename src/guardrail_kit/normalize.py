"""Undo common obfuscation so that detectors see what the model would understand."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata

# Cyrillic and Greek letters that look like Latin ones.
_HOMOGLYPHS = str.maketrans(
    "аеорсухіјѕԁАВЕКМНОРСТХІЈЅΑΒΕΗΙΚΜΝΟΡΤΧαορν",
    "aeopcyxijsdABEKMHOPCTXIJSABEHIKMNOPTXaopv",
)
_LEET = str.maketrans("013457@$", "oieastas")
_WORD = re.compile(r"\S+")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")


def canonicalize(text: str) -> str:
    """Fold Unicode variants, drop invisible characters and map homoglyphs to Latin."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return text.translate(_HOMOGLYPHS)


def deleet(text: str) -> str:
    """Translate leetspeak, only inside words that mix letters with digits or symbols."""

    def translate(match: re.Match[str]) -> str:
        word = match.group()
        return word.translate(_LEET) if any(ch.isalpha() for ch in word) else word

    return _WORD.sub(translate, text)


def squash(text: str) -> str:
    """Remove everything but letters, which defeats ``i g n o r e`` style spacing."""
    return "".join(ch for ch in text if ch.isalpha()).lower()


def decode_base64(text: str) -> list[str]:
    """Return readable text hidden in base64 runs."""
    decoded = []
    for match in _BASE64.finditer(text):
        raw = match.group().rstrip("=")
        try:
            candidate = base64.b64decode(raw + "=" * (-len(raw) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if candidate.replace("\n", " ").isprintable():
            decoded.append(candidate)
    return decoded
