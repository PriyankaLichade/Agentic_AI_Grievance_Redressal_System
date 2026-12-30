"""LangGraph node. A memory failure must never block a complaint."""
import logging

from .contracts import CaseQuery, Principal

log = logging.getLogger("case_memory")


def make_memory_node(memory):
    def node(state):
        try:
            result = memory.search(
                CaseQuery(**state["case_query"]), state["policy_view"],
                Principal("system", "case-memory-node"))
        except Exception as error:
            log.error("case memory unavailable: %s", type(error).__name__)
            result = {"status": "UNAVAILABLE", "evidence": [], "review_hint": False}
        return {"memory": result}
    return node
