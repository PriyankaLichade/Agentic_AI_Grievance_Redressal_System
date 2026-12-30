"""Central coordinator for the six specialist grievance agents."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class GrievanceWorkflowState(TypedDict):
    """In-memory state for one confirmed grievance workflow run."""

    context: dict[str, Any]
    results: dict[str, Any]
    stage_statuses: dict[str, str]
    requires_human_review: bool
    workflow_status: Literal["RUNNING", "COMPLETED", "PENDING_HUMAN_REVIEW"]


@dataclass(frozen=True)
class StageOutput:
    status: str
    result: Any
    requires_human_review: bool = False


StageHandler = Callable[[dict[str, Any]], StageOutput]


class GrievanceWorkflow:
    """Run typed agent-stage handlers through a conditional LangGraph graph.

    Database sessions and agent objects are captured by per-request handlers and
    are not stored in graph state. A durable approval/resume flow will need a
    checkpointer and persisted approval records.
    """

    _STAGES = ("Understanding", "Verification", "Retrieval", "Grouping", "Policy")

    def __init__(self, handlers: Mapping[str, StageHandler]) -> None:
        required = {*self._STAGES, "Action", "Prediction"}
        missing = required.difference(handlers)
        if missing:
            raise ValueError(f"Missing workflow stage handlers: {sorted(missing)}")
        self._handlers = dict(handlers)
        graph = StateGraph(GrievanceWorkflowState)
        for stage in self._STAGES:
            graph.add_node(stage, self._node(stage))
        graph.add_node("Action", self._node("Action"))
        graph.add_node("ApprovalPending", self._node("Action", pending=True))
        graph.add_node("Prediction", self._node("Prediction"))
        graph.add_edge(START, "Understanding")
        for current, following in zip(self._STAGES, self._STAGES[1:]):
            graph.add_edge(current, following)
        graph.add_edge("Policy", "Prediction")
        graph.add_conditional_edges(
            "Prediction",
            self._after_prediction,
            {"Action": "Action", "ApprovalPending": "ApprovalPending"},
        )
        graph.add_edge("Action", END)
        graph.add_edge("ApprovalPending", END)
        self._graph = graph.compile()

    def _node(self, stage: str, *, pending: bool = False):
        def run(state: GrievanceWorkflowState) -> dict[str, Any]:
            handler = self._handlers[stage]
            handler_context = dict(state["context"])
            if pending:
                handler_context["approval_pending"] = True
            output = handler(handler_context)
            if not isinstance(output, StageOutput):
                raise TypeError(f"{stage} handler must return StageOutput.")
            statuses = {**state["stage_statuses"], stage: output.status}
            results = {**state["results"], stage: output.result}
            needs_review = (
                state["requires_human_review"] or output.requires_human_review
            )
            context = dict(state["context"])
            context["workflow_results"] = results
            context["workflow_stage_statuses"] = statuses
            status: Literal[
                "RUNNING", "COMPLETED", "PENDING_HUMAN_REVIEW"
            ] = "RUNNING"
            if stage == "Prediction":
                status = "PENDING_HUMAN_REVIEW" if needs_review else "COMPLETED"
            elif pending:
                status = "PENDING_HUMAN_REVIEW"
            elif stage == "Action":
                status = "PENDING_HUMAN_REVIEW" if needs_review else "COMPLETED"
            return {
                "context": context,
                "results": results,
                "stage_statuses": statuses,
                "requires_human_review": needs_review,
                "workflow_status": status,
            }

        return run

    @staticmethod
    def _after_prediction(state: GrievanceWorkflowState) -> str:
        return "ApprovalPending" if state["requires_human_review"] else "Action"

    def invoke(self, context: dict[str, Any]) -> GrievanceWorkflowState:
        return self._graph.invoke(
            {
                "context": dict(context),
                "results": {},
                "stage_statuses": {},
                "requires_human_review": False,
                "workflow_status": "RUNNING",
            }
        )
