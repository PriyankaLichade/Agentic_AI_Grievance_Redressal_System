import math
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
except ImportError:
    pass


def _read_confidence_threshold() -> float:
    raw = os.getenv("CONFIDENCE_THRESHOLD", "0.80")
    try:
        threshold = float(raw)
    except ValueError as exc:
        raise ValueError("CONFIDENCE_THRESHOLD must be a number between 0 and 1") from exc
    if not 0 <= threshold <= 1:
        raise ValueError("CONFIDENCE_THRESHOLD must be a number between 0 and 1")
    return threshold


def _read_llm_provider_order() -> tuple[str, ...]:
    raw = os.getenv("LLM_PROVIDER_ORDER", "groq,gemini")
    order = tuple(provider.strip().casefold() for provider in raw.split(",") if provider.strip())
    if not order or len(set(order)) != len(order) or any(
        provider not in {"groq", "gemini"} for provider in order
    ):
        raise ValueError("LLM_PROVIDER_ORDER must list groq and/or gemini once each")
    return order


def _read_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_unit_interval(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be between 0 and 1") from exc
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


CONFIDENCE_THRESHOLD = _read_confidence_threshold()
LLM_PROVIDER_ORDER = _read_llm_provider_order()
DUPLICATE_MEANING_WEIGHT = _read_unit_interval("DUPLICATE_MEANING_WEIGHT", 0.60)
DUPLICATE_LOCATION_WEIGHT = _read_unit_interval("DUPLICATE_LOCATION_WEIGHT", 0.25)
DUPLICATE_TIME_WEIGHT = _read_unit_interval("DUPLICATE_TIME_WEIGHT", 0.15)
if not math.isclose(
    DUPLICATE_MEANING_WEIGHT + DUPLICATE_LOCATION_WEIGHT + DUPLICATE_TIME_WEIGHT,
    1.0,
    abs_tol=1e-9,
):
    raise ValueError("Duplicate score weights must sum to 1.")
DUPLICATE_WINDOW_DAYS = _read_positive_int("DUPLICATE_WINDOW_DAYS", 14)
SLA_MONITOR_INTERVAL_SECONDS = _read_positive_int(
    "SLA_MONITOR_INTERVAL_SECONDS", 900
)
SLA_AT_RISK_FRACTION = _read_unit_interval("SLA_AT_RISK_FRACTION", 0.8)
SLA_ALERT_COOLDOWN_SECONDS = _read_positive_int(
    "SLA_ALERT_COOLDOWN_SECONDS", 86400
)
RECURRENCE_WINDOW_DAYS = _read_positive_int("RECURRENCE_WINDOW_DAYS", 30)
RECURRENCE_MIN_CASES = _read_positive_int("RECURRENCE_MIN_CASES", 3)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MEMORY_EMBEDDING_MODEL = os.getenv(
    "MEMORY_EMBEDDING_MODEL", "intfloat/multilingual-e5-base"
)
MEMORY_MIN_SCORE = _read_unit_interval("MEMORY_E5_MIN_SCORE", 0.8505)
MEMORY_FALLBACK_MIN_SCORE = _read_unit_interval("MEMORY_FALLBACK_MIN_SCORE", 0.20)
DUPLICATE_MEANING_MIN_SCORE = _read_unit_interval(
    "DUPLICATE_E5_MIN_SCORE", 0.8622
)
DUPLICATE_REVIEW_SCORE = _read_unit_interval("DUPLICATE_E5_REVIEW_SCORE", 0.8423)
DUPLICATE_GROUP_SCORE = _read_unit_interval("DUPLICATE_E5_GROUP_SCORE", 0.9409)
if DUPLICATE_REVIEW_SCORE > DUPLICATE_GROUP_SCORE:
    raise ValueError("DUPLICATE_REVIEW_SCORE cannot exceed DUPLICATE_GROUP_SCORE.")

try:
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
except ValueError as exc:
    raise ValueError("LLM_TIMEOUT_SECONDS must be a positive number") from exc
if not math.isfinite(LLM_TIMEOUT_SECONDS) or LLM_TIMEOUT_SECONDS <= 0:
    raise ValueError("LLM_TIMEOUT_SECONDS must be a positive number")
