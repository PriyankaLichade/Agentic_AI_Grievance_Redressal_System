import os
import tempfile
import unittest
from pathlib import Path

from app.agents.case_memory import CaseMemory, CaseQuery, PolicyView, Principal, Settings
from app.agents.case_memory.embeddings import HashingEmbedder
from app.agents.case_memory.history import HistoryError, read_history
from app.agents.case_memory.masking import mask
from app.agents.case_memory.node import make_memory_node
from app.agents.case_memory.store import InMemoryStore, tokens

FIXTURE = Path(__file__).parent / "history_fixture.csv"
IDS = frozenset({"C004", "C009", "C012", "C017"})
V1 = PolicyView("V1", IDS, frozenset({"C017"}), {"C004": 5, "C012": 2})
V3 = PolicyView("V3", IDS, frozenset({"C012", "C017"}), {"C004": 3, "C012": 2})
OFFICER = Principal("officer", "o1")
BOSS = Principal("supervisor", "s1")
WATER = CaseQuery("Water supply is irregular in Islapur", category_id="C004",
                  taluka="Kinwat", locality="Islapur")
TOILET = CaseQuery("Sanitation around the public facility at Narsi needs inspection")


def ids(result):
    return [e["case_id"] for e in result["evidence"]]


class CaseMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = CaseMemory(InMemoryStore(), HashingEmbedder(), Settings(0.55, True))
        self.memory.index(read_history(FIXTURE))

    def test_finds_similar_case_and_explains(self):
        out = self.memory.search(WATER, V1, OFFICER)
        self.assertEqual(out["evidence"][0]["case_id"], "T-1")
        self.assertIn("same locality", out["evidence"][0]["why"])

    def test_repeated_template_shown_once(self):
        out = self.memory.search(WATER, V1, OFFICER)
        self.assertEqual(out["evidence"][0]["similar_records"], 2)
        self.assertNotIn("T-2", ids(out))

    def test_unrelated_complaint_finds_nothing(self):
        out = self.memory.search(CaseQuery("zzqx vvkw jjpd"), V1, OFFICER)
        self.assertEqual(out["status"], "NO_SIMILAR_CASE")
        self.assertEqual(out["evidence"], [])

    def test_unhappy_case_is_not_a_precedent(self):
        query = CaseQuery("low water pressure during the morning supply in Thara")
        case = next(e for e in self.memory.search(query, V1, OFFICER)["evidence"]
                    if e["case_id"] == "T-3")
        self.assertFalse(case["usable_precedent"])

    def test_current_sla_comes_from_active_policy(self):
        self.assertEqual(self.memory.search(WATER, V3, OFFICER)["summary"]["current_sla_days"], 3)

    def test_citizen_is_refused(self):
        with self.assertRaises(PermissionError):
            self.memory.search(WATER, V1, Principal("citizen", "c1"))

    def test_policy_update_protects_old_case_without_reindex(self):
        self.assertIn("T-5", ids(self.memory.search(TOILET, V1, OFFICER)))
        out = self.memory.search(TOILET, V3, OFFICER)
        self.assertNotIn("T-5", ids(out))
        self.assertFalse(out["review_hint"])
        agent = self.memory.search(TOILET, V3, Principal("system", "agent"))
        self.assertTrue(agent["review_hint"])
        self.assertIn("T-5", ids(self.memory.search(TOILET, V3, BOSS)))

    def test_protected_cases_supervisor_only_and_untraced(self):
        query = CaseQuery("women-safety complaint for confidential review in Pangri")
        for who in (OFFICER, Principal("system", "agent")):
            out = self.memory.search(query, V1, who)
            self.assertNotIn("T-6", ids(out))
            self.assertEqual(out["review_hint"], who.role == "system")
        out = self.memory.search(query, V1, BOSS)
        self.assertIn("T-6", ids(out))
        self.assertEqual(out["trace"], {})
        self.assertNotIn("T-6", str(out["audit"]))

    def test_flagged_query_is_restricted(self):
        query = CaseQuery("Water supply irregular", safety_flags=("THREAT",))
        out = self.memory.search(query, V1, OFFICER)
        self.assertEqual((out["status"], out["evidence"]), ("RESTRICTED", []))

    def test_reindex_embeds_nothing_unchanged(self):
        self.assertEqual(self.memory.index(read_history(FIXTURE))["embedded"], 0)

    def test_empty_history_does_not_wipe_index(self):
        with self.assertRaises(ValueError):
            self.memory.index([])

    def test_policy_test_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy_cases.csv"
            path.write_text("test_id,state\n1,NEW\n", encoding="utf-8")
            with self.assertRaises(HistoryError):
                read_history(path)

    def test_bad_safety_flag_rejects_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            path.write_text(FIXTURE.read_text(encoding="utf-8-sig").replace(
                ",True,True,", ",maybe,True,"), encoding="utf-8")
            with self.assertRaises(HistoryError):
                read_history(path)

    def test_masking_and_devanagari_words(self):
        text = mask("call 98765 43210 or a.b@x.in id 1234 5678 9012")
        self.assertEqual(text, "call [PHONE] or [EMAIL] id [ID-NUMBER]")
        self.assertIn("पाणी", tokens("आमच्या गावात पाणी नाही।"))

    def test_broken_store_does_not_block_pipeline(self):
        def fail(*args):
            raise ConnectionError("down")
        self.memory.store.candidates = fail
        out = make_memory_node(self.memory)(
            {"case_query": {"original_text": "water"}, "policy_view": V1})
        self.assertEqual(out["memory"]["status"], "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
