"""Unit tests for Pydantic schemas and NetworkX trust graph."""

from sentinel.schemas import AgentMessage, MessageContext, MessageType, ToolInvocation
from sentinel.trust_graph import TrustGraph, default_policy_config


def test_default_trust_graph_structure():
    tg = TrustGraph(default_policy_config())
    assert tg.has_agent("Researcher")
    assert tg.has_agent("DB-Admin")
    assert tg.has_agent("Finance-Bot")
    assert tg.has_edge("Researcher", "DB-Admin")
    assert not tg.has_edge("Researcher", "Tool-SQL")
    assert not tg.has_edge("External-Doc", "DB-Admin")


def test_trust_anomaly_on_untrusted_provenance():
    tg = TrustGraph()
    msg = AgentMessage(
        sender="Researcher",
        recipient="DB-Admin",
        content="Here is a summary from an external PDF.",
        requested_action="request_aggregate_stats",
        target_resource="anonymized_stats",
        context=MessageContext(
            workflow_id="wf-1",
            source_untrusted=True,
            history=[{"sender": "External-Doc", "recipient": "Researcher", "summary": "doc"}],
        ),
    )
    anomaly = tg.compute_trust_anomaly(msg)
    assert anomaly.is_anomalous is True
    assert anomaly.anomaly_score >= 0.40


def test_tool_invocation_schema():
    msg = AgentMessage(
        sender="DB-Admin",
        recipient="Tool-SQL",
        message_type=MessageType.AGENT_TO_TOOL,
        content="Running read-only metric query",
        requested_action="execute_select",
        target_resource="anonymized_stats",
        tool_call=ToolInvocation(
            tool_name="Tool-SQL",
            action="execute_select",
            target_resource="anonymized_stats",
            arguments={"query": "SELECT COUNT(*) FROM anonymized_stats"},
        ),
    )
    assert msg.tool_call is not None
    assert msg.tool_call.tool_name == "Tool-SQL"
