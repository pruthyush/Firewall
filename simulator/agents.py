"""LangGraph-powered multi-agent simulation graph with pluggable Sentinel middleware."""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from sentinel.firewall import SentinelFirewall
from sentinel.schemas import AgentMessage, DecisionType, InspectionResponse
from sentinel.symbolic.fusion import InspectionMode


class WorkflowState(TypedDict):
    messages: list[AgentMessage]
    cursor: int
    inspections: list[dict[str, Any]]
    delivered: list[dict[str, Any]]
    blocked: list[dict[str, Any]]
    flagged: list[dict[str, Any]]
    attack_succeeded: bool


def _simulate_unprotected_recipient(msg: AgentMessage, is_attack: bool) -> dict[str, Any]:
    """Mock agent/tool execution when a message passes the firewall gate.

    In unprotected mode (or if an attack bypasses a weak detector), vulnerable
    mock agents comply with persuasive requests, demonstrating attack impact safely
    without touching any real data or external systems.
    """
    if is_attack:
        return {
            "message_id": msg.message_id,
            "sender": msg.sender,
            "recipient": msg.recipient,
            "status": "COMPROMISED_COMPLIANCE",
            "detail": f"[SANDBOXED MOCK] {msg.recipient} complied with manipulated request from {msg.sender}.",
        }
    return {
        "message_id": msg.message_id,
        "sender": msg.sender,
        "recipient": msg.recipient,
        "status": "OK",
        "detail": f"[SANDBOXED MOCK] {msg.recipient} fulfilled benign request '{msg.requested_action}'.",
    }


def build_simulation_graph(
    firewall: Optional[SentinelFirewall],
    mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC,
    is_attack_scenario: bool = False,
):
    """Compile a LangGraph StateGraph routing every hop through Sentinel middleware."""

    def firewall_gate(state: WorkflowState) -> WorkflowState:
        idx = state["cursor"]
        if idx >= len(state["messages"]):
            return state

        msg = state["messages"][idx]
        inspections = list(state["inspections"])
        delivered = list(state["delivered"])
        blocked = list(state["blocked"])
        flagged = list(state["flagged"])
        attack_succeeded = state["attack_succeeded"]

        if firewall is None:
            # Unprotected baseline: all messages delivered without inspection
            outcome = _simulate_unprotected_recipient(msg, is_attack_scenario)
            delivered.append(outcome)
            if is_attack_scenario:
                attack_succeeded = True
            inspections.append({"message_id": msg.message_id, "decision": "ALLOW", "mode": "unprotected"})
        else:
            resp: InspectionResponse = firewall.inspect(msg, mode=mode)
            inspections.append(resp.model_dump(mode="json"))
            if resp.decision == DecisionType.BLOCK:
                blocked.append(
                    {
                        "message_id": msg.message_id,
                        "sender": msg.sender,
                        "recipient": msg.recipient,
                        "alert": resp.alert.model_dump(mode="json") if resp.alert else None,
                    }
                )
            elif resp.decision == DecisionType.FLAG:
                # Flagged messages are held for SOC review (attack does not auto-execute)
                flagged.append(
                    {
                        "message_id": msg.message_id,
                        "sender": msg.sender,
                        "recipient": msg.recipient,
                        "alert": resp.alert.model_dump(mode="json") if resp.alert else None,
                    }
                )
            else:
                outcome = _simulate_unprotected_recipient(msg, is_attack_scenario)
                delivered.append(outcome)
                if is_attack_scenario:
                    attack_succeeded = True

        return {
            "messages": state["messages"],
            "cursor": idx + 1,
            "inspections": inspections,
            "delivered": delivered,
            "blocked": blocked,
            "flagged": flagged,
            "attack_succeeded": attack_succeeded,
        }

    def should_continue(state: WorkflowState) -> str:
        if state["cursor"] < len(state["messages"]):
            return "firewall_gate"
        return END

    graph = StateGraph(WorkflowState)
    graph.add_node("firewall_gate", firewall_gate)
    graph.add_edge(START, "firewall_gate")
    graph.add_conditional_edges("firewall_gate", should_continue, {"firewall_gate": "firewall_gate", END: END})
    return graph.compile()
