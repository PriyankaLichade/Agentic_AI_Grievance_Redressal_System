"""Masks obvious identifiers. It does NOT detect names or street addresses."""
import re

PATTERNS = (
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "[EMAIL]"),
    (re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "[ID-NUMBER]"),
    (re.compile(r"(?<!\d)(\+?91[ -]?)?\d{5}[ -]?\d{5}(?!\d)"), "[PHONE]"),
)


def mask(text: str) -> str:
    for pattern, label in PATTERNS:
        text = pattern.sub(label, text)
    return text
