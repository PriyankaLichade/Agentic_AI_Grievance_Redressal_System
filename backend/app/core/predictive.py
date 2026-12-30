import hashlib
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Grievance,
    History,
    HotspotAnalysis,
)


def _normalise(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def analyze_hotspots(
    session: Session,
    *,
    period_days: int = 180,
    now: datetime | None = None,
) -> list[HotspotAnalysis]:
    current = now or datetime.now(timezone.utc)
    period_start = (current - timedelta(days=period_days)).date()
    period_end = current.date()
    grouped: dict[tuple[str, str], list[object]] = defaultdict(list)

    cases = session.scalars(
        select(Grievance).where(
            Grievance.category_id.is_not(None),
            Grievance.sensitive.is_(False),
        )
    ).all()
    for case in cases:
        if case.created_at is None:
            continue
        created = case.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if not period_start <= created.date() <= period_end:
            continue
        location = case.location if isinstance(case.location, dict) else {}
        value = location.get("value")
        if not isinstance(value, str) or not value.strip():
            continue
        grouped[(case.category_id, _normalise(value))].append(case)

    history = session.scalars(
        select(History).where(
            History.submission_date >= period_start,
            History.submission_date <= period_end,
            History.sensitive.is_(False),
        )
    ).all()
    for record in history:
        place = " ".join(
            part for part in (record.taluka, record.locality) if part
        )
        if place:
            grouped[(record.category_id, _normalise(place))].append(record)

    analyses: list[HotspotAnalysis] = []
    for (category_id, location), records in grouped.items():
        incident_ids: set[str] = set()
        case_ids: list[str] = []
        for record in records:
            if isinstance(record, Grievance):
                incident_ids.add(
                    f"incident:{record.incident_id}"
                    if record.incident_id is not None
                    else f"grievance:{record.id}"
                )
                case_ids.append(record.reference_no)
            else:
                incident_ids.add(f"history:{record.grievance_id}")
                case_ids.append(record.grievance_id)
        if len(incident_ids) < 3:
            continue

        dates = []
        for record in records:
            if isinstance(record, Grievance) and record.created_at:
                dates.append(record.created_at.date())
            elif isinstance(record, History):
                dates.append(record.submission_date)
        spread_days = (
            (max(dates) - min(dates)).days
            if dates and len(set(dates)) > 1
            else 0
        )
        confidence = min(0.9, 0.45 + 0.1 * len(incident_ids) + (0.15 if spread_days >= 30 else 0))
        possible_roots = [
            "Repeated water or pipe failures in the same locality may indicate an aging or damaged pipeline.",
            "Repeated reports may share a maintenance, drainage or inspection gap.",
        ]
        uncertainty = (
            f"Low-volume evidence: {len(records)} reports across "
            f"{len(incident_ids)} incidents; location and repair evidence require review."
        )
        if spread_days < 30:
            uncertainty = (
                f"Reports may represent one incident or closely timed repeats; "
                f"incident separation is uncertain ({spread_days} days observed)."
            )
        recommendation = "Recommend preventive inspection and record the findings for officer review."
        key = hashlib.sha256(
            f"{category_id}|{location}|{period_start}|{period_end}".encode("utf-8")
        ).hexdigest()
        existing = next(
            (
                row for row in session.scalars(select(HotspotAnalysis)).all()
                if row.category_id == category_id
                and row.location_label == location
                and row.period_start == period_start
                and row.period_end == period_end
            ),
            None,
        )
        if existing is None:
            existing = HotspotAnalysis(
                category_id=category_id,
                location_label=location,
                incident_count=len(incident_ids),
                supporting_case_ids=sorted(set(case_ids)),
                possible_root_causes=possible_roots,
                confidence=round(confidence, 2),
                uncertainty=uncertainty,
                recommendation=recommendation,
                period_start=period_start,
                period_end=period_end,
            )
        else:
            existing.incident_count = len(incident_ids)
            existing.supporting_case_ids = sorted(set(case_ids))
            existing.possible_root_causes = possible_roots
            existing.confidence = round(confidence, 2)
            existing.uncertainty = uncertainty
            existing.recommendation = recommendation
        session.add(existing)
        analyses.append(existing)
    session.commit()
    return analyses
