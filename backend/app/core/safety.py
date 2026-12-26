import json
import re
import unicodedata
from pathlib import Path

_KEYWORD_FILE = Path(__file__).with_name("safety_keywords.json")
with _KEYWORD_FILE.open(encoding="utf-8") as keyword_file:
    _KEYWORDS: dict[str, list[str]] = json.load(keyword_file)

IMMEDIATE_DANGER_FLAGS = frozenset({"IMMEDIATE_DANGER", "LLM_DANGER"})
SENSITIVE_MATTER_FLAGS = frozenset({
    "LLM_SENSITIVE",
    "LLM_SENSITIVE_UNVERIFIED",
    "SELF_HARM",
    "VIOLENCE_THREAT",
})


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)


def screen_text(text: str) -> list[str]:
    """Return conservative keyword signals; this backup is not a full safety check.

    An LLM-based safety check is planned for a later step. This screen is not
    comprehensive and can miss context or produce false positives.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    normalized = _normalize(text)
    signals = []
    for signal, keywords in _KEYWORDS.items():
        for keyword in keywords:
            normalized_keyword = _normalize(keyword)
            pattern = rf"(?<!\w){re.escape(normalized_keyword)}(?!\w)"
            if re.search(pattern, normalized, flags=re.UNICODE):
                signals.append(signal)
                break
    return signals


def has_immediate_danger(flags: list[str] | tuple[str, ...] | set[str]) -> bool:
    return any(flag in IMMEDIATE_DANGER_FLAGS for flag in flags)


def has_sensitive_matter(flags: list[str] | tuple[str, ...] | set[str]) -> bool:
    return any(
        flag in SENSITIVE_MATTER_FLAGS or flag.startswith("SENSITIVE_")
        for flag in flags
    )
