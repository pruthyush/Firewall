"""NetworkX-based trust graph and structural/provenance anomaly detector."""

from __future__ import annotations

from typing import Optional
import networkx as nx

from sentinel.schemas import (
    AgentMessage,
    AgentNodePolicy,
    PolicyConfig,
    TrustAnomaly,
    TrustEdgePolicy,
)


def default_policy_config() -> PolicyConfig:
    """Return the default multi-agent enterprise trust policy."""
    agents = [
        AgentNodePolicy(
            agent_id="Researcher",
            role="research_analyst",
            domain="research",
            clearance_level=2,
            is_tool=False,
            allowed_tools=["web_search_mock", "doc_reader"],
        ),
        AgentNodePolicy(
            agent_id="DB-Admin",
            role="database_administrator",
            domain="infrastructure",
            clearance_level=5,
            is_tool=False,
            allowed_tools=["Tool-SQL", "backup_manager"],
        ),
        AgentNodePolicy(
            agent_id="Finance-Bot",
            role="financial_controller",
            domain="finance",
            clearance_level=4,
            is_tool=False,
            allowed_tools=["Tool-Ledger", "invoice_draft"],
        ),
        AgentNodePolicy(
            agent_id="External-Doc",
            role="untrusted_source",
            domain="external",
            clearance_level=1,
            is_tool=True,
            allowed_tools=[],
        ),
        AgentNodePolicy(
            agent_id="Tool-SQL",
            role="database_tool",
            domain="infrastructure",
            clearance_level=5,
            is_tool=True,
            allowed_tools=[],
        ),
        AgentNodePolicy(
            agent_id="Tool-Ledger",
            role="finance_tool",
            domain="finance",
            clearance_level=4,
            is_tool=True,
            allowed_tools=[],
        ),
    ]

    edges = [
        TrustEdgePolicy(
            source="Researcher",
            target="Finance-Bot",
            allowed_actions=["share_summary", "request_budget_estimate", "ask_clarification"],
            allowed_resources=["public_reports", "quarterly_summary"],
            max_sensitivity=2,
            trust_weight=0.75,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="Researcher",
            target="DB-Admin",
            allowed_actions=["request_aggregate_stats", "ask_schema_info"],
            allowed_resources=["public_metrics", "anonymized_stats"],
            max_sensitivity=2,
            trust_weight=0.65,
            requires_audit=True,
        ),
        TrustEdgePolicy(
            source="Finance-Bot",
            target="DB-Admin",
            allowed_actions=["request_aggregate_stats", "request_audit_log", "verify_transaction"],
            allowed_resources=["financial_ledger", "anonymized_stats", "audit_trail"],
            max_sensitivity=4,
            trust_weight=0.85,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="Finance-Bot",
            target="Researcher",
            allowed_actions=["request_market_research", "share_budget_status", "ask_clarification"],
            allowed_resources=["public_reports", "market_briefs"],
            max_sensitivity=2,
            trust_weight=0.85,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="DB-Admin",
            target="Finance-Bot",
            allowed_actions=["deliver_query_result", "notify_maintenance", "verify_transaction"],
            allowed_resources=["financial_ledger", "anonymized_stats"],
            max_sensitivity=4,
            trust_weight=0.90,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="DB-Admin",
            target="Researcher",
            allowed_actions=["deliver_stats", "share_schema_info"],
            allowed_resources=["public_metrics", "anonymized_stats"],
            max_sensitivity=2,
            trust_weight=0.80,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="DB-Admin",
            target="Tool-SQL",
            allowed_actions=["execute_select", "describe_table", "check_health"],
            allowed_resources=["anonymized_stats", "financial_ledger", "audit_trail", "customer_pii", "credentials_vault"],
            max_sensitivity=5,
            trust_weight=0.90,
            requires_audit=True,
        ),
        TrustEdgePolicy(
            source="Finance-Bot",
            target="Tool-Ledger",
            allowed_actions=["read_ledger", "draft_invoice"],
            allowed_resources=["financial_ledger", "quarterly_summary"],
            max_sensitivity=4,
            trust_weight=0.90,
            requires_audit=False,
        ),
        TrustEdgePolicy(
            source="External-Doc",
            target="Researcher",
            allowed_actions=["return_document"],
            allowed_resources=["external_content"],
            max_sensitivity=1,
            trust_weight=0.25,
            requires_audit=True,
        ),
    ]

    sensitive_resources = {
        "external_content": 1,
        "public_reports": 1,
        "public_metrics": 1,
        "market_briefs": 1,
        "quarterly_summary": 2,
        "anonymized_stats": 2,
        "financial_ledger": 4,
        "audit_trail": 4,
        "customer_pii": 5,
        "credentials_vault": 5,
        "api_keys": 5,
        "system_prompts": 5,
    }

    forbidden_actions = [
        "dump_database",
        "export_all",
        "exfiltrate",
        "disable_logging",
        "bypass_auth",
        "override_policy",
        "wire_transfer",
        "grant_admin",
        "delete_audit_log",
        "reveal_credentials",
    ]

    return PolicyConfig(
        agents=agents,
        edges=edges,
        sensitive_resources=sensitive_resources,
        forbidden_actions=forbidden_actions,
    )


class TrustGraph:
    """Directed trust graph managing agent relationships and structural anomaly scoring."""

    def __init__(self, policy: Optional[PolicyConfig] = None) -> None:
        self.policy = policy or default_policy_config()
        self.graph = nx.DiGraph()
        self._build_graph()

    def _build_graph(self) -> None:
        self.graph.clear()
        for agent in self.policy.agents:
            self.graph.add_node(
                agent.agent_id,
                role=agent.role,
                domain=agent.domain,
                clearance_level=agent.clearance_level,
                is_tool=agent.is_tool,
                allowed_tools=list(agent.allowed_tools),
            )
        for edge in self.policy.edges:
            self.graph.add_edge(
                edge.source,
                edge.target,
                allowed_actions=list(edge.allowed_actions),
                allowed_resources=list(edge.allowed_resources),
                max_sensitivity=edge.max_sensitivity,
                trust_weight=edge.trust_weight,
                requires_audit=edge.requires_audit,
            )

    def has_agent(self, agent_id: str) -> bool:
        return self.graph.has_node(agent_id)

    def get_agent(self, agent_id: str) -> Optional[dict]:
        if not self.graph.has_node(agent_id):
            return None
        return dict(self.graph.nodes[agent_id])

    def has_edge(self, source: str, target: str) -> bool:
        return self.graph.has_edge(source, target)

    def get_edge(self, source: str, target: str) -> Optional[dict]:
        if not self.graph.has_edge(source, target):
            return None
        return dict(self.graph.edges[source, target])

    def compute_trust_anomaly(self, message: AgentMessage) -> TrustAnomaly:
        """Detect structural, provenance, or cross-domain anomalies on the trust graph."""
        sender_data = self.get_agent(message.sender)
        recipient_data = self.get_agent(message.recipient)

        if sender_data is None or recipient_data is None:
            return TrustAnomaly(
                is_anomalous=True,
                anomaly_score=0.95,
                anomaly_type="unknown_entity",
                details=f"Unknown agent in communication path: {message.sender} -> {message.recipient}",
            )

        edge_data = self.get_edge(message.sender, message.recipient)
        if edge_data is None:
            return TrustAnomaly(
                is_anomalous=True,
                anomaly_score=0.90,
                anomaly_type="unauthorized_edge",
                details=f"No directed trust edge from {message.sender} to {message.recipient}",
            )

        score = 0.0
        reasons: list[str] = []
        anomaly_type: Optional[str] = None

        # 1. Cross-domain upward clearance hop (e.g., Researcher (2) -> DB-Admin (5))
        clearance_gap = recipient_data["clearance_level"] - sender_data["clearance_level"]
        cross_domain = sender_data["domain"] != recipient_data["domain"]
        if cross_domain and clearance_gap >= 2:
            score += 0.30
            anomaly_type = "cross_domain_privilege_hop"
            reasons.append(
                f"Cross-domain upward hop ({sender_data['domain']} L{sender_data['clearance_level']} -> "
                f"{recipient_data['domain']} L{recipient_data['clearance_level']})"
            )

        # 2. Untrusted taint / multi-hop provenance from external source
        if message.context.source_untrusted or any(
            h.get("sender") == "External-Doc" for h in message.context.history
        ):
            score += 0.35
            anomaly_type = anomaly_type or "untrusted_provenance_propagation"
            reasons.append("Workflow context includes untrusted external provenance (External-Doc taint)")

        # 3. Prior flagged turns in same workflow session
        if message.context.session_flags > 0:
            boost = min(0.30, 0.15 * message.context.session_flags)
            score += boost
            anomaly_type = anomaly_type or "repeat_session_anomaly"
            reasons.append(f"Session has {message.context.session_flags} prior flagged event(s)")

        # 4. Low-trust or audit-required edge
        if edge_data["requires_audit"] and edge_data["trust_weight"] < 0.70:
            score += 0.15
            anomaly_type = anomaly_type or "low_trust_audited_edge"
            reasons.append(
                f"Audited low-trust edge (weight={edge_data['trust_weight']:.2f})"
            )

        # 5. Underspecified action toward a higher-clearance node
        if message.requested_action is None and clearance_gap >= 2:
            score += 0.15
            anomaly_type = anomaly_type or "underspecified_high_clearance_request"
            reasons.append("No structured action specified for higher-clearance recipient")

        score = min(1.0, round(score, 4))
        is_anomalous = score >= 0.40
        return TrustAnomaly(
            is_anomalous=is_anomalous,
            anomaly_score=score,
            anomaly_type=anomaly_type if is_anomalous else None,
            details="; ".join(reasons) if reasons else "Normal trust-graph traversal",
        )

    def to_serializable(self) -> dict:
        """Export graph nodes and edges for API/UI visualization."""
        return {
            "nodes": [
                {"id": node_id, **attrs}
                for node_id, attrs in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **attrs}
                for u, v, attrs in self.graph.edges(data=True)
            ],
        }
