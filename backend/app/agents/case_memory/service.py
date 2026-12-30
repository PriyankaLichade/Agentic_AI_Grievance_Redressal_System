import os
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from statistics import median

from .masking import mask
from .store import fingerprint, tokens

ROLES = {"officer", "supervisor", "system"}
BAD_FEEDBACK = "Not satisfied"


@dataclass
class Settings:
    min_score: float = 0.84
    calibrated: bool = False
    top_k: int = 5
    candidates: int = 60

    @classmethod
    def from_env(cls):
        value = os.getenv("CM_MIN_SCORE")
        return cls(float(value), True) if value else cls()


def days_taken(case):
    if not case.resolved:
        return None
    return (date.fromisoformat(case.resolved) - date.fromisoformat(case.submitted)).days


def usable(case):
    return (case.status in ("Resolved", "Closed") and case.resolved is not None
            and case.feedback != BAD_FEEDBACK)


class CaseMemory:
    def __init__(self, store, embedder, settings=None):
        self.store, self.embedder = store, embedder
        self.settings = settings or Settings.from_env()

    def index(self, cases):
        if not cases:
            raise ValueError("Refusing to replace the history with an empty file")
        known = self.store.fingerprints()
        marks = {c.case_id: fingerprint(c, self.embedder.model_name) for c in cases}
        changed = [c for c in cases if known.get(c.case_id) != marks[c.case_id]]
        vectors = self.embedder.embed_passages([c.text for c in changed]) if changed else []
        removed = set(known) - set(marks)
        self.store.save([(c, v, marks[c.case_id]) for c, v in zip(changed, vectors)], removed)
        return {"embedded": len(changed), "unchanged": len(cases) - len(changed),
                "removed": len(removed)}

    def search(self, query, policy, principal):
        if principal.role not in ROLES or not principal.user_id:
            raise PermissionError("Case memory is for authorised staff and agents only")

        def protected(case):
            return (case.sensitive or case.identity_hiding
                    or case.category_id in policy.protected_ids
                    or case.category_id not in policy.category_ids)

        query_protected = bool(query.safety_flags) or query.category_id in policy.protected_ids
        texts = [mask(t) for t in (query.original_text, query.english_text) if t.strip()]
        if not texts:
            raise ValueError("Empty complaint")
        words = set().union(*(tokens(t) for t in texts))

        best = {}
        for text in texts:
            vector = self.embedder.embed_query(text)
            for case, sim in self.store.candidates(vector, words, self.settings.candidates):
                if case.case_id not in best or sim > best[case.case_id][1]:
                    best[case.case_id] = (case, sim)
        relevant = [(c, s) for c, s in best.values() if s >= self.settings.min_score]
        review_hint = any(protected(c) for c, _ in relevant)
        may_see_protected = principal.role == "supervisor"
        if principal.role == "officer":
            review_hint = False
        visible = [(c, s) for c, s in relevant if may_see_protected or not protected(c)]

        result = {
            "status": "OK", "policy_version": policy.version, "evidence": [],
            "summary": None, "category_votes": {}, "review_hint": review_hint,
            "note": "Supporting evidence only. Policy and officers decide.",
            "warnings": [] if self.settings.calibrated else
                        ["Similarity threshold is not calibrated"],
        }
        if query_protected and not may_see_protected:
            result.update(status="RESTRICTED", review_hint=True)
            visible = []
        elif not visible:
            result["status"] = "NO_SIMILAR_CASE"

        if visible:
            ranked = sorted((self._score(c, s, query, words) for c, s in visible),
                            key=lambda r: (-r["rank_score"], r["case"].case_id))
            result["evidence"] = [self._evidence(r, protected(r["case"]))
                                  for r in self._diverse(ranked)[:self.settings.top_k]]
            result["summary"] = self._summary([r["case"] for r in ranked], query, policy)
            result["category_votes"] = dict(Counter(r["case"].category_id for r in ranked))

        hidden = query_protected or any(e["protected"] for e in result["evidence"])
        result["trace"] = {} if hidden else {
            "case_ids": [e["case_id"] for e in result["evidence"]],
            "scores": [e["similarity"] for e in result["evidence"]]}
        result["audit"] = {
            "actor": "AI_SYSTEM", "action": "CASE_MEMORY_SEARCH",
            "model": self.embedder.model_name, "confidence": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reasoning": f"status={result['status']}; threshold={self.settings.min_score}; "
                         f"policy={policy.version}"}
        return result

    def _score(self, case, similarity, query, words):
        score, why = similarity, [f"meaning similarity {similarity:.2f}"]
        if query.category_id and case.category_id == query.category_id:
            score += 0.02
            why.append("same suggested category")
        if query.locality and case.locality.lower() == query.locality.lower():
            score += 0.01
            why.append("same locality")
        elif query.taluka and case.taluka.lower() == query.taluka.lower():
            score += 0.005
            why.append("same taluka")
        shared = sorted(words & tokens(case.text))
        if shared:
            score += min(len(shared), 4) * 0.005
            why.append("shared words: " + ", ".join(shared[:4]))
        if case.feedback == BAD_FEEDBACK:
            score -= 0.02
            why.append("ranked lower: citizen was not satisfied")
        return {"case": case, "similarity": similarity, "rank_score": score, "why": why}

    def _diverse(self, ranked):
        groups = {}
        for item in ranked:
            c = item["case"]
            template = c.text.lower().replace(c.locality.lower() or "\0", "")
            key = (c.category_id, template, c.resolution)
            if key in groups:
                groups[key]["similar_records"] += 1
            else:
                groups[key] = {**item, "similar_records": 1}
        return list(groups.values())

    def _evidence(self, item, is_protected):
        c, taken = item["case"], days_taken(item["case"])
        cautions = []
        if not c.resolved:
            cautions.append("still open: no outcome yet")
        if c.feedback == BAD_FEEDBACK:
            cautions.append("citizen was not satisfied: do not copy this action")
        return {
            "case_id": c.case_id, "category_id": c.category_id, "taluka": c.taluka,
            "locality": c.locality, "complaint": c.text, "status": c.status,
            "action_taken": c.resolution if c.resolved else None, "days_taken": taken,
            "sla_days_then": c.sla_days,
            "met_sla": None if taken is None or c.sla_days is None else taken <= c.sla_days,
            "feedback": c.feedback, "usable_precedent": usable(c),
            "similarity": round(item["similarity"], 4), "why": item["why"],
            "similar_records": item["similar_records"], "cautions": cautions,
            "protected": is_protected}

    def _summary(self, cases, query, policy):
        resolved = [c for c in cases if days_taken(c) is not None]
        timed = [c for c in resolved if c.sla_days is not None]
        actions = {}
        for c in cases:
            if usable(c) and c.resolution:
                actions.setdefault(c.resolution, []).append(c.case_id)
        current = query.effective_sla_days or policy.sla_days.get(query.category_id)
        typical = median(days_taken(c) for c in resolved) if resolved else None
        return {
            "similar_cases": len(cases), "resolved": len(resolved),
            "median_days": typical, "current_sla_days": current,
            "exceeded_their_sla": sum(days_taken(c) > c.sla_days for c in timed),
            "slower_than_current_sla": (None if typical is None or current is None
                                        else typical > current),
            "not_satisfied": sum(c.feedback == BAD_FEEDBACK for c in cases),
            "past_actions": [{"action": a, "case_ids": ids[:5], "count": len(ids)}
                             for a, ids in sorted(actions.items(),
                                                  key=lambda x: (-len(x[1]), x[0]))[:3]]}
