import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.import_data import ImportFailed, import_all
from app.db.models import Base, CaseTimelineEvent, Category, Grievance

# Deliberately invented names: the code must not depend on the official ones.
DEPT = "\ufeffdepartment_id,department_name\nX1,Alpha Office\n"
CAT = ("\ufeffcategory_id,category,subcategory,responsible_department_id,default_assignee,"
       "sla_days,sensitive,identity_hiding,default_priority,auto_resolution_allowed\n"
       "Z9,New Topic,New Sub,X1,Officer,4,{flag},False,LOW,True\n")
HIST = ("grievance_id,complaint_text,category_id,submission_date,resolution_date,"
        "status,sensitive,identity_hiding\n"
        "H1,something happened,Z9,2026-01-01,,Submitted,False,False\n")


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def test_timeline_event_metadata_keeps_database_column_name():
    assert CaseTimelineEvent.event_metadata.property.columns[0].name == "metadata"
    assert CaseTimelineEvent.__table__.c["metadata"].name == "metadata"


def write(folder, flag="False"):
    (folder / "department_directory.csv").write_text(DEPT, encoding="utf-8")
    (folder / "grievance_category_master.csv").write_text(CAT.format(flag=flag), encoding="utf-8")
    (folder / "mock_grievance_history.csv").write_text(HIST, encoding="utf-8")


def test_unseen_data_imports(db, tmp_path):
    write(tmp_path)
    assert import_all(db, tmp_path)["categories"] == 1
    assert import_all(db, tmp_path)["categories"] == 1  # safe to run again


def test_bad_safety_flag_changes_nothing(db, tmp_path):
    write(tmp_path)
    import_all(db, tmp_path)
    write(tmp_path, flag="maybe")
    with pytest.raises(ImportFailed):
        import_all(db, tmp_path)
    assert db.scalar(select(func.count()).select_from(Category)) == 1


@pytest.mark.parametrize("closer", ["AI_SYSTEM", None])
def test_ai_cannot_close_sensitive(db, closer):
    db.add(Grievance(reference_no="R1", original_text="x", sensitive=True,
                     status="CLOSED", closed_by=closer))
    with pytest.raises(IntegrityError):
        db.commit()


def test_officer_can_close_sensitive(db):
    db.add(Grievance(reference_no="R2", original_text="x", sensitive=True,
                     status="CLOSED", closed_by="HUMAN_OFFICER"))
    db.commit()
