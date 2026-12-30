import hashlib
import math
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import config
from app.db.models import (
    AuditLog,
    CaseAssignment,
    Category,
    Grievance,
    History,
    RecurrenceSignal,
    SlaAlert,
    SlaTestClock,
)

_ACTIVE_STATUSES = (
    "SUBMITTED",
    "ASSIGNED",
    "IN_PROGRESS",
    "REOPENED",
    "RESOLUTION_PROPOSED",
)
_STAGE_START_ACTION = {
    "ASSIGNED": {"CASE_ASSIGNED", "CASE_CLAIMED"},
    "IN_PROGRESS": {"CASE_WORK_STARTED"},
    "RESOLUTION_PROPOSED": {"RESOLUTION_PROPOSED"},
    "REOPENED": {"CITIZEN_DISPUTED_RESOLUTION"},
}


def effective_now(session: Session, now: datetime | None = None) -> datetime:
    if now is not None:
        return _aware(now)
    clock = session.get(SlaTestClock, 1)
    if clock is not None and clock.enabled and clock.frozen_at is not None:
        return _aware(clock.frozen_at)
    return datetime.now(timezone.utc)


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _p80(durations: list[int]) -> float:
    ordered = sorted(durations)
    if not ordered:
        return 0.0
    return float(ordered[max(0, math.ceil(0.8 * len(ordered)) - 1)])


def _historical_durations(session: Session) -> dict[str, list[int]]:
    rows = session.scalars(
        select(History).where(
            History.sensitive.is_(False),
            History.resolution_date.is_not(None),
        )
    ).all()
    durations: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if row.resolution_date and row.submission_date:
            durations[row.category_id].append(
                max(0, (row.resolution_date - row.submission_date).days)
            )
    return durations


def _stage_started_at(
    session: Session,
    grievance: Grievance,
) -> datetime:
    actions = _STAGE_START_ACTION.get(grievance.status)
    if not actions:
        return _aware(grievance.created_at)
    latest = session.scalar(
        select(AuditLog.timestamp)
        .where(
            AuditLog.reference_no == grievance.reference_no,
            AuditLog.action.in_(actions),
        )
        .order_by(AuditLog.timestamp.desc(), AuditLog.id.desc())
        .limit(1)
    )
    return _aware(latest) if latest else _aware(grievance.created_at)


def _officer_loads(session: Session) -> dict[str, int]:
    active = session.scalars(
        select(Grievance).where(Grievance.status.in_(_ACTIVE_STATUSES))
    ).all()
    loads: dict[str, int] = defaultdict(int)
    for grievance in active:
        assignment = session.get(CaseAssignment, grievance.id)
        if assignment and assignment.assignee:
            loads[assignment.assignee] += 1
    return loads


def load_sla_reference_data(
    session: Session,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    return _historical_durations(session), _officer_loads(session)


def calculate_sla_metrics(
    session: Session,
    grievance: Grievance,
    current_time: datetime,
    *,
    duration_samples: dict[str, list[int]] | None = None,
    officer_loads: dict[str, int] | None = None,
) -> dict:
    samples_by_category = (
        duration_samples if duration_samples is not None
        else _historical_durations(session)
    )
    loads_by_officer = (
        officer_loads if officer_loads is not None else _officer_loads(session)
    )
    assignment = session.get(CaseAssignment, grievance.id)
    category = session.get(Category, grievance.category_id) if grievance.category_id else None
    samples = samples_by_category.get(grievance.category_id or "", [])
    sample_size = len(samples)
    baseline_days = _p80(samples) if samples else (
        float(assignment.sla_days) if assignment and assignment.sla_days
        else float(category.sla_days) if category and category.sla_days
        else 0.0
    )
    if baseline_days <= 0:
        return {
            "risk_state": "UNKNOWN",
            "elapsed_days": None,
            "expected_days": None,
            "historical_sample_size": sample_size,
            "officer_load": 0,
        }
    assignee = assignment.assignee if assignment else None
    officer_load = loads_by_officer.get(assignee, 0) if assignee else 0
    expected_days = baseline_days * (1 + min(officer_load, 20) * 0.03)
    elapsed_days = max(
        0.0,
        (current_time - _stage_started_at(session, grievance)).total_seconds()
        / 86400,
    )
    if elapsed_days >= expected_days:
        risk_state = "BREACHED"
    elif elapsed_days >= expected_days * config.SLA_AT_RISK_FRACTION:
        risk_state = "AT_RISK"
    else:
        risk_state = "ON_TRACK"
    return {
        "risk_state": risk_state,
        "elapsed_days": round(elapsed_days, 2),
        "expected_days": round(expected_days, 2),
        "historical_sample_size": sample_size,
        "officer_load": officer_load,
    }


def _record_sla_alerts(
    session: Session,
    current_time: datetime,
    duration_samples: dict[str, list[int]],
    officer_loads: dict[str, int],
) -> int:
    from app.agents.predictive import PredictiveAgent, PredictiveRequest

    grievances = session.scalars(
        select(Grievance).where(Grievance.status.in_(_ACTIVE_STATUSES))
    ).all()
    updated_count = 0
    for grievance in grievances:
        prediction = PredictiveAgent().predict(
            session,
            PredictiveRequest(
                grievance_id=grievance.id,
                reference_no=grievance.reference_no,
                as_of=current_time,
            ),
        )
        if prediction.risk_level == "Low":
            continue
        risk_state = (
            "BREACHED"
            if prediction.risk_state == "BREACHED"
            else "AT_RISK"
        )

        alert = session.scalar(
            select(SlaAlert).where(
                SlaAlert.grievance_id == grievance.id,
                SlaAlert.stage == grievance.status,
            )
        )
        cooldown_active = bool(
            alert is not None
            and alert.cooldown_until is not None
            and _aware(alert.cooldown_until) > current_time
        )
        same_condition = bool(
            alert is not None
            and alert.risk_level == prediction.risk_level
            and alert.risk_state == risk_state
        )
        if alert is not None and same_condition and cooldown_active:
            continue
        if alert is None:
            alert = SlaAlert(
                grievance_id=grievance.id,
                stage=grievance.status,
                risk_state=risk_state,
                elapsed_days=prediction.elapsed_days or 0,
                expected_days=prediction.expected_days or 0,
                historical_sample_size=prediction.historical_sample_size,
                officer_load=prediction.officer_load,
            )
            session.add(alert)
            updated_count += 1
        alert.risk_state = risk_state
        alert.risk_level = prediction.risk_level
        alert.breach_risk_score = prediction.breach_risk_score
        alert.prediction_reasons = list(prediction.prediction_reasons)
        alert.recommended_action = prediction.recommended_action
        alert.configured_sla_days = prediction.configured_sla_duration
        alert.remaining_days = prediction.remaining_sla_duration
        alert.estimated_resolution_days = (
            prediction.estimated_resolution_duration
        )
        alert.prediction_timestamp = prediction.prediction_timestamp
        alert.alert_status = "ACTIVE"
        alert.last_alert_at = current_time
        alert.cooldown_until = current_time + timedelta(
            seconds=config.SLA_ALERT_COOLDOWN_SECONDS
        )
        alert.elapsed_days = prediction.elapsed_days or 0
        alert.expected_days = prediction.expected_days or 0
        alert.historical_sample_size = prediction.historical_sample_size
        alert.officer_load = prediction.officer_load
        session.add(alert)
    return updated_count


def _normalise_location(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _record_recurrence(
    session: Session,
    current_time: datetime,
) -> int:
    period_start = (current_time - timedelta(days=config.RECURRENCE_WINDOW_DAYS)).date()
    period_end = current_time.date()
    cases = session.scalars(
        select(Grievance).where(
            Grievance.sensitive.is_(False),
            Grievance.category_id.is_not(None),
        )
    ).all()
    grouped: dict[tuple[str, str], list[Grievance]] = defaultdict(list)
    for grievance in cases:
        created_at = _aware(grievance.created_at)
        if not period_start <= created_at.date() <= period_end:
            continue
        location = grievance.location if isinstance(grievance.location, dict) else {}
        value = location.get("value")
        if not location.get("verified") or not isinstance(value, str) or not value.strip():
            continue
        grouped[(grievance.category_id, _normalise_location(value))].append(grievance)

    for history in session.scalars(
        select(History).where(
            History.sensitive.is_(False),
            History.submission_date >= period_start,
            History.submission_date <= period_end,
        )
    ).all():
        broad_place = _normalise_location(" ".join(
            part for part in (history.taluka, history.locality) if part
        ))
        if broad_place:
            grouped[(history.category_id, broad_place)].append(history)  # type: ignore[arg-type]

    touched = set()
    for (category_id, location_key), records in grouped.items():
        incident_ids: set[str] = set()
        live_case_count = 0
        related_ids: list[str] = []
        history_ids: list[str] = []
        live_ids: list[str] = []
        for record in records:
            if isinstance(record, Grievance):
                live_case_count += 1
                live_ids.append(record.reference_no)
                related_ids.append(record.reference_no)
                incident_ids.add(
                    f"incident:{record.incident_id}"
                    if record.incident_id is not None
                    else f"grievance:{record.id}"
                )
            else:
                history_ids.append(record.grievance_id)
                related_ids.append(record.grievance_id)
                incident_ids.add(f"history:{record.grievance_id}")
        key = hashlib.sha256(
            f"{category_id}|{location_key}".encode("utf-8")
        ).hexdigest()
        touched.add(key)
        signal = session.scalar(
            select(RecurrenceSignal).where(RecurrenceSignal.signal_key == key)
        )
        if signal is None:
            signal = RecurrenceSignal(
                signal_key=key,
                category_id=category_id,
                location_label=location_key[:120],
                period_start=period_start,
                period_end=period_end,
            )
        signal.case_count = len(records)
        signal.incident_count = len(incident_ids)
        if len(incident_ids) == 1 and len(records) > 1:
            recurrence_type = "DUPLICATE_CLUSTER"
        elif history_ids and live_ids:
            recurrence_type = "RECURRING_AFTER_RESOLUTION"
        elif len(incident_ids) >= 3:
            recurrence_type = "CHRONIC_PATTERN"
        else:
            recurrence_type = "UNKNOWN"
        signal.recurrence_type = recurrence_type
        signal.related_grievance_ids = list(dict.fromkeys(related_ids))
        signal.recurrence_risk_level = (
            "Critical"
            if len(incident_ids) >= 5
            else "High"
            if len(incident_ids) >= 3
            else "Medium"
            if len(incident_ids) >= 2
            else "Low"
        )
        signal.supporting_reasons = [
            f"{len(records)} cases in the configured recurrence window.",
            f"{len(incident_ids)} distinct incidents or historical records.",
            (
                "Multiple submissions belong to the same incident."
                if recurrence_type == "DUPLICATE_CLUSTER"
                else "A resolved historical case is followed by a live complaint."
                if recurrence_type == "RECURRING_AFTER_RESOLUTION"
                else "Multiple distinct incidents repeat the same category/location."
                if recurrence_type == "CHRONIC_PATTERN"
                else "The pattern is not yet sufficiently distinct."
            ),
        ]
        signal.period_start = period_start
        signal.period_end = period_end
        signal.updated_at = current_time
        session.add(signal)

    for signal in session.scalars(select(RecurrenceSignal)).all():
        if signal.signal_key not in touched:
            signal.case_count = 0
            signal.incident_count = 0
            signal.period_start = period_start
            signal.period_end = period_end
            signal.updated_at = current_time
            session.add(signal)

    return len(touched)


def run_sla_monitor(session: Session, now: datetime | None = None) -> dict[str, int]:
    current_time = effective_now(session, now)
    samples = _historical_durations(session)
    loads = _officer_loads(session)
    alert_count = _record_sla_alerts(session, current_time, samples, loads)
    recurrence_count = _record_recurrence(session, current_time)
    session.commit()
    return {
        "alerts_created": alert_count,
        "recurrence_signals": recurrence_count,
        "historical_categories": len(samples),
        "test_clock_active": int(
            (clock := session.get(SlaTestClock, 1)) is not None and clock.enabled
        ),
    }


def recurrence_signal_is_active(signal: RecurrenceSignal) -> bool:
    return signal.incident_count >= config.RECURRENCE_MIN_CASES
