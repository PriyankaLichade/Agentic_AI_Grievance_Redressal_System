"""The data shapes shared with the other agents."""
import csv
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Principal:
    role: str
    user_id: str


@dataclass(frozen=True)
class CaseQuery:
    original_text: str
    english_text: str = ""
    category_id: str | None = None
    taluka: str = ""
    locality: str = ""
    safety_flags: tuple = ()
    effective_sla_days: int | None = None


@dataclass(frozen=True)
class PolicyView:
    version: str
    category_ids: frozenset
    protected_ids: frozenset
    sla_days: dict

    @classmethod
    def from_master_csv(cls, path, version):
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids, protected, sla = set(), set(), {}
        for row in rows:
            cid = row["category_id"].strip()
            flags = [row["sensitive"].strip(), row["identity_hiding"].strip()]
            if any(v not in ("True", "False") for v in flags):
                raise ValueError(f"{cid}: safety flags must be True or False")
            ids.add(cid)
            sla[cid] = int(row["sla_days"])
            if "True" in flags:
                protected.add(cid)
        return cls(version, frozenset(ids), frozenset(protected), sla)


@dataclass
class Case:
    case_id: str
    text: str
    category_id: str
    taluka: str
    locality: str
    submitted: str
    resolved: str | None
    status: str
    resolution: str
    feedback: str
    sla_days: int | None
    sensitive: bool
    identity_hiding: bool
    extra: dict = field(default_factory=dict)
