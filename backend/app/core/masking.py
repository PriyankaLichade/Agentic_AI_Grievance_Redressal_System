import re

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_PHONE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s().-]?)?(?:\d[\s().-]?){9}\d(?!\d)"
)


def mask_text(text: str) -> str:
    """Mask email, phone, and Aadhaar-like numbers; this does not detect names or addresses."""
    masked = _EMAIL.sub("[REDACTED_EMAIL]", text)
    masked = _AADHAAR.sub("[REDACTED_AADHAAR]", masked)
    return _PHONE.sub("[REDACTED_PHONE]", masked)
