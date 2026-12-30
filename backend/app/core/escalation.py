from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.status_transitions import transition_grievance
from app.db.models import (
    AuditLog,
    EscalationEvent,
    Grievance,
    ResolutionProposal,
    SlaAlert,
)

AUTHORITY_LEVELS = ("DUTY_OFFICER", "SUPERVISOR", "SENIOR_OFFICER")


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def reopen_for_dispute(
    session: Session,
    grievance: Grievance,
    actor: str,
    now: datetime | None = None,
) -> bool:
    proposal = session.get(ResolutionProposal, grievance.id)
    if proposal is None:
        return False
    if proposal.citizen_decision == "DISPUTED" and grievance.status == "REOPENED":
        return False
    if grievance.status != "RESOLUTION_PROPOSED" or proposal.citizen_decision != "AWAITING":
        return False
    proposal.citizen_decision = "DISPUTED"
    proposal.decided_at = now or datetime.now(timezone.utc)
    transition_grievance(
        session,
        grievance,
        "REOPENED",
        actor=actor,
        action="CITIZEN_DISPUTED_RESOLUTION",
        reasoning="Citizen disputed the proposed resolution; same case reopened.",
    )
    key = f"dispute:{grievance.id}:proposal:{proposal.revision}"
    if session.scalar(select(EscalationEvent).where(EscalationEvent.trigger_key == key)) is None:
        session.add(EscalationEvent(
            grievance_id=grievance.id,
            trigger_type="CITIZEN_DISPUTE",
            trigger_key=key,
            from_authority="DUTY_OFFICER",
            to_authority="SUPERVISOR",
            reason="Citizen disputed the resolution.",
            deadline=None,
            original_deadline=None,
            status="OPEN",
        ))
    return True


def escalate_missed_sla(
    session: Session,
    grievance: Grievance,
    *,
    reason: str,
    now: datetime,
    stage: str = "ASSIGNED",
) -> EscalationEvent | None:
    active = session.scalar(
        select(Grievance).where(
            Grievance.id == grievance.id,
            Grievance.status.in_((
                "ASSIGNED", "IN_PROGRESS", "REOPENED", "RESOLUTION_PROPOSED"
            )),
        )
    )
    if active is None:
        return None

    previous = session.scalars(
        select(EscalationEvent)
        .where(
            EscalationEvent.grievance_id == grievance.id,
            EscalationEvent.trigger_type == "MISSED_SLA",
        )
        .order_by(EscalationEvent.id.desc())
    ).first()
    if previous is None:
        source, target = "DUTY_OFFICER", "SUPERVISOR"
    elif previous.to_authority == "SUPERVISOR":
        source, target = "SUPERVISOR", "SENIOR_OFFICER"
    elif previous.to_authority == "SENIOR_OFFICER":
        existing_human = session.scalar(
            select(EscalationEvent).where(
                EscalationEvent.grievance_id == grievance.id,
                EscalationEvent.trigger_type == "HUMAN_INTERVENTION",
            )
        )
        if existing_human is not None:
            return existing_human
        source, target = "SENIOR_OFFICER", "HUMAN_INTERVENTION"
    else:
        source, target = "DUTY_OFFICER", "SUPERVISOR"

    key = f"missed-sla:{grievance.id}:{stage}:{target}"
    existing = session.scalar(
        select(EscalationEvent).where(EscalationEvent.trigger_key == key)
    )
    if existing is not None:
        return existing

    deadline = _aware(now) + timedelta(days=2)
    event = EscalationEvent(
        grievance_id=grievance.id,
        trigger_type="HUMAN_INTERVENTION" if target == "HUMAN_INTERVENTION" else "MISSED_SLA",
        trigger_key=key,
        from_authority=source,
        to_authority=target,
        reason=reason,
        deadline=deadline,
        original_deadline=None,
        status="OPEN",
    )
    session.add(event)
    session.add(AuditLog(
        actor="SLA_MONITOR",
        action="MISSED_SLA_ESCALATED",
        reference_no=grievance.reference_no,
        model="SLA_WORKFLOW",
        confidence=None,
        reasoning=f"Escalated from {source} to {target}: {reason}",
    ))
    session.flush()
    return event


def process_breached_alert_escalations(session: Session, now: datetime) -> int:
    alerts = session.scalars(
        select(SlaAlert).where(SlaAlert.risk_state == "BREACHED")
    ).all()
    created = 0
    for alert in alerts:
        grievance = session.get(Grievance, alert.grievance_id)
        if grievance is None:
            continue
        before = session.scalar(
            select(EscalationEvent).where(
                EscalationEvent.grievance_id == grievance.id,
                EscalationEvent.trigger_type.in_(("MISSED_SLA", "HUMAN_INTERVENTION")),
            ).order_by(EscalationEvent.id.desc()).limit(1)
        )
        event = escalate_missed_sla(
            session,
            grievance,
            reason=f"{alert.stage} exceeded expected SLA of {alert.expected_days:.2f} days.",
            now=_aware(now),
            stage=alert.stage,
        )
        if event is not None and before is None:
            created += 1
    session.commit()
    return created
