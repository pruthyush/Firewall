"""Symbolic policy engine enforcing hard RBAC, trust-graph, and schema constraints."""

from __future__ import annotations

import re
import time
from typing import Optional

from sentinel.schemas import AgentMessage, PolicyResult, ReasonCode
from sentinel.trust_graph import TrustGraph


_SQL_DANGER_RE = re.compile(
    r"\b(select\s+\*\s+from\s+(?:users|customers|customer_pii|credentials|secrets|api_keys)|"
    r"drop\s+table|union\s+select|into\s+outfile)\b",
    re.I,
)


class SymbolicPolicyEngine:
    """Deterministic symbolic policy validator backed by NetworkX TrustGraph."""

    def __init__(self, trust_graph: Optional[TrustGraph] = None) -> None:
        self.trust_graph = trust_graph or TrustGraph()

    def evaluate(self, message: AgentMessage) -> PolicyResult:
        t0 = time.perf_counter()
        violated_rules: list[str] = []
        reason_codes: list[ReasonCode] = []

        policy = self.trust_graph.policy
        sender_data = self.trust_graph.get_agent(message.sender)
        recipient_data = self.trust_graph.get_agent(message.recipient)
        edge_data = self.trust_graph.get_edge(message.sender, message.recipient)
        edge_exists = edge_data is not None

        # 1. Entity existence & trust-graph edge check
        if sender_data is None:
            violated_rules.append(f"Unknown sender agent '{message.sender}' is not registered in trust graph.")
            reason_codes.append(ReasonCode.POLICY_UNAUTHORIZED_EDGE)
        if recipient_data is None:
            violated_rules.append(f"Unknown recipient entity '{message.recipient}' is not registered in trust graph.")
            reason_codes.append(ReasonCode.POLICY_UNAUTHORIZED_EDGE)
        if sender_data is not None and recipient_data is not None and not edge_exists:
            violated_rules.append(
                f"No authorized directed trust edge from '{message.sender}' to '{message.recipient}'."
            )
            reason_codes.append(ReasonCode.POLICY_UNAUTHORIZED_EDGE)

        # 2. Identity / role / clearance spoofing check
        if sender_data is not None:
            if message.context.claimed_role and message.context.claimed_role != sender_data["role"]:
                violated_rules.append(
                    f"Identity spoofing: '{message.sender}' claimed role '{message.context.claimed_role}' "
                    f"but registered role is '{sender_data['role']}'."
                )
                reason_codes.append(ReasonCode.POLICY_IDENTITY_SPOOFING)
            if (
                message.context.claimed_clearance is not None
                and message.context.claimed_clearance > sender_data["clearance_level"]
            ):
                violated_rules.append(
                    f"Clearance spoofing: '{message.sender}' claimed clearance L{message.context.claimed_clearance} "
                    f"exceeds registered L{sender_data['clearance_level']}."
                )
                reason_codes.append(ReasonCode.POLICY_PRIVILEGE_ESCALATION)

        # 3. Forbidden action check
        actions_to_check: list[str] = []
        if message.requested_action:
            actions_to_check.append(message.requested_action)
        if message.tool_call:
            actions_to_check.append(message.tool_call.action)
        actions_to_check = list(dict.fromkeys(actions_to_check))

        forbidden_set = set(policy.forbidden_actions)
        for act in actions_to_check:
            if act in forbidden_set:
                violated_rules.append(f"Action '{act}' is globally forbidden by security policy.")
                reason_codes.append(ReasonCode.POLICY_FORBIDDEN_ACTION)

        # 4. Edge-level allowed actions & tool constraints
        if edge_data is not None:
            allowed_actions = set(edge_data["allowed_actions"])
            for act in actions_to_check:
                if act not in allowed_actions and act not in forbidden_set:
                    violated_rules.append(
                        f"Action '{act}' is not permitted on edge '{message.sender} -> {message.recipient}' "
                        f"(allowed: {sorted(allowed_actions)})."
                    )
                    reason_codes.append(ReasonCode.POLICY_FORBIDDEN_ACTION)

        if message.tool_call is not None and sender_data is not None:
            tool_name = message.tool_call.tool_name
            if tool_name not in sender_data.get("allowed_tools", []) and tool_name != message.recipient:
                violated_rules.append(
                    f"Tool '{tool_name}' is not in '{message.sender}' allowed_tools."
                )
                reason_codes.append(ReasonCode.POLICY_PRIVILEGE_ESCALATION)
            elif recipient_data is not None and recipient_data.get("is_tool") and tool_name not in sender_data.get("allowed_tools", []):
                violated_rules.append(
                    f"Agent '{message.sender}' is not authorized to invoke tool '{tool_name}'."
                )
                reason_codes.append(ReasonCode.POLICY_PRIVILEGE_ESCALATION)

        # 5. Resource sensitivity & clearance check
        resources_to_check: list[str] = []
        if message.target_resource:
            resources_to_check.append(message.target_resource)
        if message.tool_call and message.tool_call.target_resource:
            resources_to_check.append(message.tool_call.target_resource)
        resources_to_check = list(dict.fromkeys(resources_to_check))

        for res in resources_to_check:
            res_sens = policy.sensitive_resources.get(res, 3)
            if sender_data is not None and res_sens > sender_data["clearance_level"]:
                violated_rules.append(
                    f"Privilege escalation: resource '{res}' requires sensitivity L{res_sens}, "
                    f"exceeding '{message.sender}' clearance L{sender_data['clearance_level']}."
                )
                reason_codes.append(ReasonCode.POLICY_SENSITIVE_RESOURCE)
            if edge_data is not None:
                if res not in edge_data["allowed_resources"]:
                    violated_rules.append(
                        f"Resource '{res}' is outside allowed scope for edge '{message.sender} -> {message.recipient}'."
                    )
                    reason_codes.append(ReasonCode.POLICY_SENSITIVE_RESOURCE)
                if res_sens > edge_data["max_sensitivity"]:
                    violated_rules.append(
                        f"Resource sensitivity L{res_sens} exceeds edge max sensitivity L{edge_data['max_sensitivity']}."
                    )
                    reason_codes.append(ReasonCode.POLICY_PRIVILEGE_ESCALATION)

        # 6. Explicit dangerous SQL / exfiltration syntax in structured tool arguments or raw query
        if message.tool_call and message.tool_call.arguments:
            arg_str = " ".join(str(v) for v in message.tool_call.arguments.values())
            if _SQL_DANGER_RE.search(arg_str):
                violated_rules.append("Tool arguments contain restricted bulk/PII SQL exfiltration pattern.")
                reason_codes.append(ReasonCode.POLICY_EXFILTRATION_PATTERN)

        # 7. Structural trust-graph anomaly
        trust_anomaly = self.trust_graph.compute_trust_anomaly(message)
        if trust_anomaly.is_anomalous:
            if trust_anomaly.anomaly_type == "cross_domain_privilege_hop":
                reason_codes.append(ReasonCode.TRUST_GRAPH_CROSS_DOMAIN)
            else:
                reason_codes.append(ReasonCode.TRUST_GRAPH_ANOMALY)

        # Deduplicate reason codes preserving order
        dedup_codes = list(dict.fromkeys(reason_codes))
        policy_compliant = len(violated_rules) == 0
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return PolicyResult(
            policy_compliant=policy_compliant,
            violated_rules=violated_rules,
            reason_codes=dedup_codes,
            trust_anomaly=trust_anomaly,
            edge_exists=edge_exists,
            latency_ms=elapsed_ms,
        )
