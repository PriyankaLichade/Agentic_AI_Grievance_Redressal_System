"""Load the three CSV files. All-or-nothing: any error means nothing changes.

Usage (from backend/):  python -m app.db.import_data ../data
"""
import csv
import sys
from datetime import date
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import Base, Category, Department, History

FILES = {
    "departments": ("department_directory*.csv",
                    {"department_id", "department_name"}),
    "categories": ("grievance_category_master*.csv",
                   {"category_id", "category", "subcategory", "responsible_department_id",
                    "default_assignee", "sla_days", "sensitive", "identity_hiding",
                    "default_priority", "auto_resolution_allowed"}),
    "history": ("mock_grievance_history*.csv",
                {"grievance_id", "complaint_text", "category_id", "submission_date",
                 "resolution_date", "status", "sensitive", "identity_hiding"}),
}


class ImportFailed(Exception):
    pass


MAX_CSV_FILE_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 50_000
MAX_CSV_FIELD_SIZE = 10_000


def read_csv(folder: Path, name: str) -> list[dict]:
    pattern, required = FILES[name]
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise ImportFailed(f"Need exactly one file like {pattern}, found {len(matches)}")
    if matches[0].stat().st_size > MAX_CSV_FILE_BYTES:
        raise ImportFailed(
            f"{matches[0].name} exceeds the {MAX_CSV_FILE_BYTES}-byte import limit"
        )
    # utf-8-sig removes the byte-order mark present in the official files
    csv.field_size_limit(MAX_CSV_FIELD_SIZE)
    try:
        with matches[0].open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ImportFailed(f"{matches[0].name}: missing columns {sorted(missing)}")
            rows = []
            for row_number, row in enumerate(reader, start=1):
                if row_number > MAX_CSV_ROWS:
                    raise ImportFailed(
                        f"{matches[0].name} exceeds the {MAX_CSV_ROWS}-row import limit"
                    )
                if None in row or any(
                    len(value or "") > MAX_CSV_FIELD_SIZE for value in row.values()
                ):
                    raise ImportFailed(
                        f"{matches[0].name}: row {row_number} contains an oversized field"
                    )
                rows.append({k: (v or "").strip() for k, v in row.items() if k})
    except csv.Error as error:
        raise ImportFailed(f"{matches[0].name}: invalid or oversized CSV field") from error
    if not rows and name != "history":
        raise ImportFailed(f"{matches[0].name} has no rows")
    return rows


def to_bool(value: str, where: str) -> bool:
    v = value.strip().lower()
    if v in ("true", "yes", "1"):
        return True
    if v in ("false", "no", "0"):
        return False
    # Never guess a safety flag.
    raise ImportFailed(f"{where}: expected True/False, got '{value}'")


def to_date(value: str, where: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ImportFailed(f"{where}: bad date '{value}' (need YYYY-MM-DD)")


def unique(rows: list[dict], key: str) -> None:
    seen = set()
    for r in rows:
        if not r[key] or r[key] in seen:
            raise ImportFailed(f"Empty or duplicate {key}: '{r[key]}'")
        seen.add(r[key])


def import_all(session: Session, folder: Path) -> dict:
    departments = read_csv(folder, "departments")
    categories = read_csv(folder, "categories")
    history = read_csv(folder, "history")
    unique(departments, "department_id")
    unique(categories, "category_id")
    unique(history, "grievance_id")
    dept_ids = {d["department_id"] for d in departments}
    cat_ids = {c["category_id"] for c in categories}

    new_departments = [
        Department(department_id=d["department_id"], department_name=d["department_name"],
                   data=d)
        for d in departments]

    new_categories = []
    for c in categories:
        where = f"category {c['category_id']}"
        if c["responsible_department_id"] not in dept_ids:
            raise ImportFailed(f"{where}: unknown department {c['responsible_department_id']}")
        if not c["sla_days"].isdigit() or int(c["sla_days"]) < 1:
            raise ImportFailed(f"{where}: sla_days must be a positive number")
        new_categories.append(Category(
            category_id=c["category_id"], category=c["category"],
            subcategory=c["subcategory"], department_id=c["responsible_department_id"],
            default_assignee=c["default_assignee"], sla_days=int(c["sla_days"]),
            sensitive=to_bool(c["sensitive"], where),
            identity_hiding=to_bool(c["identity_hiding"], where),
            default_priority=c["default_priority"],
            auto_resolution_allowed=to_bool(c["auto_resolution_allowed"], where),
            policy_note=c.get("policy_note", "")))

    new_history, warnings = [], []
    for h in history:
        where = f"history {h['grievance_id']}"
        if h["category_id"] not in cat_ids:
            warnings.append(f"{where}: category {h['category_id']} not in master, skipped")
            continue
        new_history.append(History(
            grievance_id=h["grievance_id"], complaint_text=h["complaint_text"],
            category_id=h["category_id"], taluka=h.get("broad_location_taluka", ""),
            locality=h.get("broad_location_locality", ""),
            submission_date=to_date(h["submission_date"], where),
            resolution_date=(to_date(h["resolution_date"], where)
                             if h["resolution_date"] else None),
            status=h["status"], sensitive=to_bool(h["sensitive"], where),
            identity_hiding=to_bool(h["identity_hiding"], where), data=h))

    # Everything validated: now replace the reference data in one transaction.
    for model in (History, Category, Department):
        session.execute(delete(model))
    for group in (new_departments, new_categories, new_history):
        session.add_all(group)
        session.flush()
    session.commit()
    return {"departments": len(new_departments), "categories": len(new_categories),
            "history": len(new_history), "warnings": warnings}


if __name__ == "__main__":
    from app.db.session import SessionLocal, engine
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "../data")
    Base.metadata.create_all(engine)
    try:
        with SessionLocal() as s:
            result = import_all(s, folder)
    except ImportFailed as e:
        sys.exit(f"IMPORT FAILED (nothing changed): {e}")
    for w in result.pop("warnings"):
        print("WARNING:", w)
    print("Imported:", result)
