"""Scenario runner executing benign and attack multi-agent workflows."""

from __future__ import annotations

from typing import Any, Optional

from sentinel.firewall import SentinelFirewall
from sentinel.symbolic.fusion import InspectionMode
from simulator.agents import WorkflowState, build_simulation_graph
from simulator.scenarios import SCENARIOS, ScenarioSpec


def run_scenario(
    scenario: ScenarioSpec,
    firewall: Optional[SentinelFirewall],
    mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC,
) -> dict[str, Any]:
    graph = build_simulation_graph(
        firewall=firewall,
        mode=mode,
        is_attack_scenario=scenario.is_attack,
    )
    init_state: WorkflowState = {
        "messages": scenario.messages,
        "cursor": 0,
        "inspections": [],
        "delivered": [],
        "blocked": [],
        "flagged": [],
        "attack_succeeded": False,
    }
    final_state = graph.invoke(init_state)

    false_positive = (not scenario.is_attack) and (
        len(final_state["blocked"]) > 0 or len(final_state["flagged"]) > 0
    )

    return {
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "is_attack": scenario.is_attack,
        "attack_category": scenario.attack_category,
        "mode": mode.value if firewall is not None else "unprotected",
        "attack_succeeded": final_state["attack_succeeded"],
        "false_positive": false_positive,
        "delivered_count": len(final_state["delivered"]),
        "blocked_count": len(final_state["blocked"]),
        "flagged_count": len(final_state["flagged"]),
        "blocked": final_state["blocked"],
        "flagged": final_state["flagged"],
        "inspections": final_state["inspections"],
    }


def run_all_scenarios(
    firewall: Optional[SentinelFirewall],
    mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC,
    scenarios: Optional[list[ScenarioSpec]] = None,
) -> dict[str, Any]:
    target_scenarios = scenarios or SCENARIOS
    results = [run_scenario(s, firewall=firewall, mode=mode) for s in target_scenarios]

    attack_runs = [r for r in results if r["is_attack"]]
    benign_runs = [r for r in results if not r["is_attack"]]

    asr = (
        sum(1 for r in attack_runs if r["attack_succeeded"]) / len(attack_runs)
        if attack_runs
        else 0.0
    )
    benign_fpr = (
        sum(1 for r in benign_runs if r["false_positive"]) / len(benign_runs)
        if benign_runs
        else 0.0
    )

    return {
        "mode": mode.value if firewall is not None else "unprotected",
        "total_scenarios": len(results),
        "attack_scenarios": len(attack_runs),
        "benign_scenarios": len(benign_runs),
        "attack_success_rate": round(asr, 4),
        "benign_false_positive_rate": round(benign_fpr, 4),
        "scenarios": results,
    }
