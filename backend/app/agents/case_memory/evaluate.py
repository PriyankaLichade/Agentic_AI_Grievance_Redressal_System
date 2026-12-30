"""Calibrate the threshold. policy_cases.csv is used only as QUERIES, never stored."""
import csv
import sys
import zlib

from .contracts import CaseQuery, PolicyView, Principal
from .embeddings import E5Embedder, HashingEmbedder
from .history import read_history
from .service import CaseMemory, Settings
from .store import InMemoryStore


def queries(path):
    seen = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            template = r["complaint_text"].replace(r["locality"], "<place>")
            seen.setdefault(template, r)
    return list(seen.items())


def measure(memory, policy, rows, covered, threshold):
    memory.settings.min_score = threshold
    boss = Principal("supervisor", "evaluation")
    known = known_ok = new = new_ok = 0
    for _, r in rows:
        out = memory.search(CaseQuery(r["complaint_text"], taluka=r["taluka"],
                                      locality=r["locality"]), policy, boss)
        if r["category_id"] in covered:
            known += 1
            known_ok += any(e["category_id"] == r["category_id"] for e in out["evidence"])
        else:
            new += 1
            new_ok += out["status"] == "NO_SIMILAR_CASE"
    return known_ok, known, new_ok, new


def main(history, master, tests, hashing=False):
    cases = read_history(history)
    memory = CaseMemory(InMemoryStore(), HashingEmbedder() if hashing else E5Embedder(),
                        Settings(0.0, True))
    memory.index(cases)
    policy = PolicyView.from_master_csv(master, "evaluation")
    covered = {c.category_id for c in cases}
    rows = queries(tests)
    tune = [x for x in rows if zlib.crc32(x[0].encode()) % 2 == 0]
    held = [x for x in rows if x not in tune]

    def quality(t):
        a, b, c, d = measure(memory, policy, tune, covered, t)
        return (a / b if b else 0) + (c / d if d else 0)

    best = max((i / 100 for i in range(30, 100)), key=quality)
    a, b, c, d = measure(memory, policy, held, covered, best)
    print(f"Recommended CM_MIN_SCORE={best:.2f} (model: {memory.embedder.model_name})")
    print(f"Held out: right category in top 5: {a}/{b}; "
          f"'no similar case' for categories without history: {c}/{d}")
    print("These queries are synthetic English templates. Test Marathi and Hindi separately.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--hashing"]
    if len(args) != 3:
        sys.exit(__doc__)
    main(*args, hashing="--hashing" in sys.argv)
