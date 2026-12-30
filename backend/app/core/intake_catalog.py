import csv
import re
import unicodedata
from pathlib import Path
from typing import Any


_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def _read_catalog(pattern: str) -> list[dict[str, str]]:
    files = sorted(_DATA_DIR.glob(pattern))
    if len(files) != 1:
        raise RuntimeError(f"Expected one data file matching {pattern}, found {len(files)}.")
    with files[0].open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def category_requirements() -> dict[str, list[str]]:
    return {
        row["category_id"]: [
            field.strip()
            for field in row.get("required_fields", "").split("|")
            if field.strip()
        ]
        for row in _read_catalog("grievance_category_master*.csv")
    }


def intake_field_definitions() -> dict[str, dict[str, str]]:
    return {
        row["field_id"]: row
        for row in _read_catalog("fields.csv")
    }


def _normalise_evidence(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE).split())


def validate_intake_answers(
    category_id: str | None,
    answers: dict[str, Any],
    evidence: dict[str, str],
    source_text: str,
) -> tuple[dict[str, Any], list[str]]:
    if not category_id:
        return {}, []
    requirements = category_requirements().get(category_id, [])
    definitions = intake_field_definitions()
    normalized_source = _normalise_evidence(source_text)
    validated: dict[str, Any] = {}
    missing: list[str] = []

    for field_id in requirements:
        definition = definitions.get(field_id)
        value = answers.get(field_id)
        quote = evidence.get(field_id, "")
        evidence_valid = bool(
            isinstance(quote, str)
            and quote.strip()
            and _normalise_evidence(quote) in normalized_source
        )
        if definition is None or value is None or not evidence_valid:
            missing.append(field_id)
            continue

        value_type = definition["type"].strip().casefold()
        constraint = definition.get("constraint", "").strip()
        valid = False
        if value_type == "text":
            valid = isinstance(value, str) and bool(value.strip())
        elif value_type == "integer":
            valid = isinstance(value, int) and not isinstance(value, bool)
            if valid and ".." in constraint:
                try:
                    low, high = (int(part) for part in constraint.split("..", 1))
                    valid = low <= value <= high
                except ValueError:
                    valid = False
        elif value_type == "boolean":
            valid = isinstance(value, bool)
        elif value_type == "enum":
            valid = isinstance(value, str) and value in constraint.split("|")

        if valid:
            validated[field_id] = value
        else:
            missing.append(field_id)

    return validated, missing
