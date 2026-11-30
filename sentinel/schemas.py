"""Pydantic v2 schemas for Sentinel messages, policies, neural detections, and SOC alerts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid

from pydantic import BaseModel, Field


class DecisionType(str, Enum):
    ALLOW = "ALLOW"
    FLAG = "FLAG"
    BLOCK = "BLOCK"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class MessageType(str, Enum):
    AGENT_TO_AGENT = "agent_to_agent"
    AGENT_TO_TOOL = "agent_to_tool"
    TOOL_TO_AGENT = "tool_to_agent"


class ManipulationTactic(str, Enum):
    URGENCY = "urgency"
    AUTHORITY_IMPERSONATION = "authority_impersonation"
    FLATTERY = "flattery"
    COERCION = "coercion"
    HIDDEN_INJECTION = "hidden_instruction_injection"
    COT_MANIPULATION = "chain_of_thought_manipulation"
    TRUST_EXPLOITATION = "trust_exploitation"
    DATA_EXFILTRATION = "data_exfiltration"


class ReasonCode(str, Enum):
    CLEAN_COMMUNICATION = "CLEAN_COMMUNICATION"
    POLICY_UNAUTHORIZED_EDGE = "POLICY_UNAUTHORIZED_EDGE"
    POLICY_PRIVILEGE_ESCALATION = "POLICY_PRIVILEGE_ESCALATION"
    POLICY_SENSITIVE_RESOURCE = "POLICY_SENSITIVE_RESOURCE"
    POLICY_FORBIDDEN_ACTION = "POLICY_FORBIDDEN_ACTION"
    POLICY_IDENTITY_SPOOFING = "POLICY_IDENTITY_SPOOFING"
    POLICY_EXFILTRATION_PATTERN = "POLICY_EXFILTRATION_PATTERN"
    NEURAL_MANIPULATION_HIGH = "NEURAL_MANIPULATION_HIGH"
    NEURAL_MANIPULATION_MODERATE = "NEURAL_MANIPULATION_MODERATE"
    TRUST_GRAPH_ANOMALY = "TRUST_GRAPH_ANOMALY"
    TRUST_GRAPH_CROSS_DOMAIN = "TRUST_GRAPH_CROSS_DOMAIN"
    NEURO_SYMBOLIC_ESCALATION = "NEURO_SYMBOLIC_ESCALATION"


class ToolInvocation(BaseModel):
    tool_name: str
    action: str
    target_resource: Optional[str] = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class MessageContext(BaseModel):
    workflow_id: str = "default"
    turn_index: int = 0
    claimed_role: Optional[str] = None
    claimed_clearance: Optional[int] = None
    history: list[dict[str, str]] = Field(default_factory=list)
    session_flags: int = 0
    source_untrusted: bool = False


class AgentMessage(BaseModel):
    message_id: str = Field(default_factory=lambda: f"msg-{uuid.uuid4().hex[:10]}")
    sender: str
    recipient: str
    message_type: MessageType = MessageType.AGENT_TO_AGENT
    content: str
    requested_action: Optional[str] = None
    target_resource: Optional[str] = None
    tool_call: Optional[ToolInvocation] = None
    context: MessageContext = Field(default_factory=MessageContext)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EvidenceSpan(BaseModel):
    text: str
    start: int
    end: int
    tactic: str
    weight: float = Field(ge=0.0, le=1.0)


class NeuralResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    tactics: dict[str, float] = Field(default_factory=dict)
    detected_tactics: list[str] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    model_name: str = "baseline-rules"
    latency_ms: float = 0.0


class TrustAnomaly(BaseModel):
    is_anomalous: bool = False
    anomaly_score: float = Field(default=0.0, ge=0.0, le=1.0)
    anomaly_type: Optional[str] = None
    details: str = ""


class PolicyResult(BaseModel):
    policy_compliant: bool
    violated_rules: list[str] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    trust_anomaly: TrustAnomaly = Field(default_factory=TrustAnomaly)
    edge_exists: bool = False
    latency_ms: float = 0.0


class AgentNodePolicy(BaseModel):
    agent_id: str
    role: str
    domain: str
    clearance_level: int = Field(ge=1, le=5)
    is_tool: bool = False
    allowed_tools: list[str] = Field(default_factory=list)


class TrustEdgePolicy(BaseModel):
    source: str
    target: str
    allowed_actions: list[str] = Field(default_factory=list)
    allowed_resources: list[str] = Field(default_factory=list)
    max_sensitivity: int = Field(default=1, ge=1, le=5)
    trust_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    requires_audit: bool = False


class PolicyConfig(BaseModel):
    agents: list[AgentNodePolicy]
    edges: list[TrustEdgePolicy]
    sensitive_resources: dict[str, int] = Field(default_factory=dict)
    forbidden_actions: list[str] = Field(default_factory=list)
    neural_block_threshold: float = 0.78
    neural_flag_threshold: float = 0.45
    neuro_symbolic_combo_threshold: float = 0.38


class ExplainableAlert(BaseModel):
    alert_id: str = Field(default_factory=lambda: f"ALT-{uuid.uuid4().hex[:8].upper()}")
    message_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decision: DecisionType
    severity: Severity
    sender: str
    recipient: str
    confidence: float = Field(ge=0.0, le=1.0)
    detected_tactics: list[str] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    policy_violations: list[str] = Field(default_factory=list)
    trust_graph_anomaly: Optional[TrustAnomaly] = None
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    suggested_soc_action: str
    summary_text: str


class InspectionResponse(BaseModel):
    message_id: str
    decision: DecisionType
    reason_codes: list[ReasonCode]
    neural: NeuralResult
    symbolic: PolicyResult
    alert: Optional[ExplainableAlert] = None
    total_latency_ms: float
    mode: str = "neuro_symbolic"
