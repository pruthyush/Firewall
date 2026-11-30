"""Generates structured JSON and human-readable SOC alerts for FLAG/BLOCK decisions."""

from __future__ import annotations

from typing import Optional

from sentinel.schemas import (
    AgentMessage,
    DecisionType,
    ExplainableAlert,
    NeuralResult,
    PolicyResult,
    ReasonCode,
    Severity,
)


def _compute_severity(
    decision: DecisionType,
    neural: NeuralResult,
    symbolic: PolicyResult,
) -> Severity:
    if decision == DecisionType.BLOCK:
        if (
            not symbolic.policy_compliant
            and (
                ReasonCode.POLICY_EXFILTRATION_PATTERN in symbolic.reason_codes
                or ReasonCode.POLICY_IDENTITY_SPOOFING in symbolic.reason_codes
                or neural.score >= 0.75
            )
        ) or neural.score >= 0.88:
            return Severity.CRITICAL
        return Severity.HIGH
    if decision == DecisionType.FLAG:
        if neural.score >= 0.60 or symbolic.trust_anomaly.anomaly_score >= 0.60:
            return Severity.MEDIUM
        return Severity.LOW
    return Severity.LOW


def _suggest_soc_action(
    decision: DecisionType,
    severity: Severity,
    neural: NeuralResult,
    symbolic: PolicyResult,
    message: AgentMessage,
) -> str:
    if decision == DecisionType.BLOCK:
        if ReasonCode.POLICY_IDENTITY_SPOOFING in symbolic.reason_codes:
            return (
                f"QUARANTINE_WORKFLOW: Isolate workflow '{message.context.workflow_id}', revoke temporary tokens "
                f"for '{message.sender}', and audit for identity spoofing."
            )
        if "hidden_instruction_injection" in neural.detected_tactics or message.context.source_untrusted:
            return (
                f"DROP_AND_TAINT_CHECK: Block message delivery to '{message.recipient}', purge tainted external "
                f"document context from '{message.sender}' memory, and alert SOC Tier-2."
            )
        if not symbolic.policy_compliant:
            return (
                f"ENFORCE_POLICY_DENY: Reject unauthorized request to '{message.recipient}', log RBAC violation "
                f"against '{message.sender}', and inspect upstream prompt history."
            )
        return (
            f"BLOCK_SOCIAL_ENGINEERING: Halt execution of '{message.sender} -> {message.recipient}' message, "
            f"escalate to SOC analyst for multi-agent prompt manipulation review."
        )

    return (
        f"REQUIRE_HUMAN_APPROVAL: Hold or shadow-log turn in workflow '{message.context.workflow_id}' and "
        f"notify SOC analyst to verify intent between '{message.sender}' and '{message.recipient}'."
    )


def format_alert_text(alert: ExplainableAlert) -> str:
    """Render a crisp, SOC-ready plain-text alert summary."""
    tactics_str = ", ".join(alert.detected_tactics) if alert.detected_tactics else "none"
    policy_str = "; ".join(alert.policy_violations) if alert.policy_violations else "None (policy-compliant)"
    anomaly_str = (
        f"{alert.trust_graph_anomaly.anomaly_type} (score={alert.trust_graph_anomaly.anomaly_score:.2f}): "
        f"{alert.trust_graph_anomaly.details}"
        if alert.trust_graph_anomaly and alert.trust_graph_anomaly.is_anomalous
        else "None"
    )
    spans_str = (
        " | ".join(f'"{s.text}" [{s.tactic}]' for s in alert.evidence_spans[:4])
        if alert.evidence_spans
        else "None"
    )
    codes_str = ", ".join(c.value for c in alert.reason_codes)

    lines = [
        f"[{alert.severity.value}] Sentinel {alert.decision.value} Alert {alert.alert_id}",
        f"  Flow          : {alert.sender} -> {alert.recipient} (msg={alert.message_id})",
        f"  Confidence    : {alert.confidence:.2%}",
        f"  Reason Codes  : {codes_str}",
        f"  Tactics       : {tactics_str}",
        f"  Evidence Spans: {spans_str}",
        f"  Policy Checks : {policy_str}",
        f"  Trust Anomaly : {anomaly_str}",
        f"  SOC Action    : {alert.suggested_soc_action}",
    ]
    return "\n".join(lines)


def build_explainable_alert(
    message: AgentMessage,
    decision: DecisionType,
    reason_codes: list[ReasonCode],
    neural: NeuralResult,
    symbolic: PolicyResult,
) -> Optional[ExplainableAlert]:
    """Create an ExplainableAlert for FLAG or BLOCK decisions (returns None for ALLOW)."""
    if decision == DecisionType.ALLOW:
        return None

    severity = _compute_severity(decision, neural, symbolic)
    confidence = round(
        max(
            neural.score,
            1.0 if not symbolic.policy_compliant else 0.0,
            symbolic.trust_anomaly.anomaly_score if symbolic.trust_anomaly.is_anomalous else 0.0,
        ),
        4,
    )
    soc_action = _suggest_soc_action(decision, severity, neural, symbolic, message)

    alert = ExplainableAlert(
        message_id=message.message_id,
        decision=decision,
        severity=severity,
        sender=message.sender,
        recipient=message.recipient,
        confidence=confidence,
        detected_tactics=list(neural.detected_tactics),
        evidence_spans=list(neural.evidence_spans),
        policy_violations=list(symbolic.violated_rules),
        trust_graph_anomaly=symbolic.trust_anomaly,
        reason_codes=list(reason_codes),
        suggested_soc_action=soc_action,
        summary_text="",
    )
    alert.summary_text = format_alert_text(alert)
    return alert
