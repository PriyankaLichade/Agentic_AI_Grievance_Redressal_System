"""Reads the ORIGINAL history CSV. Policy test files are refused."""
import csv
from datetime import date

from .contracts import Case
from .masking import mask

REQUIRED = {"grievance_id", "complaint_text", "category_id", "broad_location_taluka",
            "broad_location_locality", "submission_date", "resolution_date", "status",
            "resolution_text", "citizen_feedback", "sla_days", "sensitive",
            "identity_hiding"}


class HistoryError(ValueError):
    pass


def _flag(value, where):
    if value not in ("True", "False"):
        raise HistoryError(f"{where}: safety flag must be True or False")
    return value == "True"


def read_history(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = set(reader.fieldnames or [])
        if "test_id" in header:
            raise HistoryError("This is a policy test file. It must never be history.")
        if REQUIRED - header:
            raise HistoryError(f"Missing columns: {sorted(REQUIRED - header)}")
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in reader]

    cases, seen = [], set()
    for number, r in enumerate(rows, start=2):
        where = f"row {number}"
        cid = r["grievance_id"]
        if not cid or cid in seen:
            raise HistoryError(f"{where}: empty or duplicate grievance_id")
        if not r["complaint_text"] or not r["category_id"]:
            raise HistoryError(f"{where}: complaint_text and category_id are required")
        seen.add(cid)
        try:
            submitted = date.fromisoformat(r["submission_date"])
            if r["resolution_date"] and date.fromisoformat(r["resolution_date"]) < submitted:
                raise HistoryError(f"{where}: resolved before it was submitted")
            sla = int(r["sla_days"]) if r["sla_days"] else None
        except HistoryError:
            raise
        except ValueError:
            raise HistoryError(f"{where}: bad date or sla_days")
        cases.append(Case(
            cid, mask(r["complaint_text"]), r["category_id"], r["broad_location_taluka"],
            r["broad_location_locality"], r["submission_date"],
            r["resolution_date"] or None, r["status"], mask(r["resolution_text"]),
            r["citizen_feedback"], sla, _flag(r["sensitive"], where),
            _flag(r["identity_hiding"], where)))
    return cases
