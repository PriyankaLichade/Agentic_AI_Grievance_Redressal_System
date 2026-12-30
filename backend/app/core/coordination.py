from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.masking import mask_text
from app.db.models import (
    AuditLog,
    DepartmentTask,
    DepartmentTransfer,
    Grievance,
)


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def create_department_task(
    session: Session,
    grievance: Grievance,
    *,
    department_id: str,
    title: str,
    owner: str,
    due_at: datetime,
    depends_on_task_id: int | None = None,
    priority: str = "NORMAL",
) -> DepartmentTask:
    if depends_on_task_id is not None:
        dependency = session.get(DepartmentTask, depends_on_task_id)
        if dependency is None or dependency.grievance_id != grievance.id:
            raise ValueError("Task dependency must belong to the same grievance.")
    task = DepartmentTask(
        grievance_id=grievance.id,
        department_id=department_id,
        title=title.strip(),
        owner=owner.strip(),
        status="WAITING" if depends_on_task_id is not None else "READY",
        priority=priority,
        due_at=_aware(due_at),
        depends_on_task_id=depends_on_task_id,
    )
    session.add(task)
    session.flush()
    session.add(AuditLog(
        actor=owner,
        action="DEPARTMENT_TASK_CREATED",
        reference_no=grievance.reference_no,
        model="WORKFLOW",
        confidence=None,
        reasoning=f"Linked department task created for {department_id}.",
    ))
    return task


def refresh_task_readiness(session: Session, grievance_id: int) -> None:
    tasks = session.scalars(
        select(DepartmentTask)
        .where(DepartmentTask.grievance_id == grievance_id)
        .order_by(DepartmentTask.id)
    ).all()
    by_id = {task.id: task for task in tasks}
    changed = True
    while changed:
        changed = False
        for task in tasks:
            if task.status in {"COMPLETED", "STOPPED"}:
                continue
            if task.depends_on_task_id is None:
                if task.status == "WAITING":
                    task.status = "READY"
                    changed = True
                continue
            dependency = by_id.get(task.depends_on_task_id)
            if dependency is not None and dependency.status == "COMPLETED":
                if task.status == "WAITING":
                    task.status = "READY"
                    changed = True


def transfer_department_task(
    session: Session,
    task: DepartmentTask,
    *,
    to_department_id: str,
    transferred_by: str,
    reason: str,
    progress_made: bool = False,
) -> DepartmentTask:
    from_department_id = task.department_id
    if from_department_id == to_department_id:
        raise ValueError("A task cannot be transferred to the same department.")
    safe_reason = mask_text(reason.strip())
    transfer = DepartmentTransfer(
        task_id=task.id,
        from_department_id=from_department_id,
        to_department_id=to_department_id,
        transferred_by=transferred_by,
        reason=safe_reason,
        progress_delta=progress_made,
    )
    session.add(transfer)
    task.department_id = to_department_id
    task.owner = to_department_id
    task.status = "READY"
    session.flush()

    loop = detect_handoff_loop(session, task.id)
    if loop:
        task.status = "STOPPED"
        task.owner = "SENIOR_OFFICER"
        session.add(AuditLog(
            actor=transferred_by,
            action="HANDOFF_LOOP_STOPPED",
            reference_no=session.get(Grievance, task.grievance_id).reference_no,
            model="WORKFLOW",
            confidence=None,
            reasoning="Repeated A to B to A transfer without progress stopped; senior officer assigned.",
        ))
    else:
        session.add(AuditLog(
            actor=transferred_by,
            action="DEPARTMENT_TASK_TRANSFERRED",
            reference_no=session.get(Grievance, task.grievance_id).reference_no,
            model="WORKFLOW",
            confidence=None,
            reasoning=safe_reason,
        ))
    return task


def detect_handoff_loop(session: Session, task_id: int) -> bool:
    transfers = session.scalars(
        select(DepartmentTransfer)
        .where(DepartmentTransfer.task_id == task_id)
        .order_by(DepartmentTransfer.created_at, DepartmentTransfer.id)
    ).all()
    if len(transfers) < 2:
        return False
    recent = transfers[-2:]
    if any(transfer.progress_delta for transfer in recent):
        return False
    first, second = recent
    return (
        first.from_department_id is not None
        and first.from_department_id == second.to_department_id
        and first.to_department_id == second.from_department_id
    )
