"""Neuro-symbolic decision fusion layer combining neural scores, policy checks, and trust-graph anomalies."""

from __future__ import annotations

from enum import Enum

from sentinel.schemas import (
    DecisionType,
    NeuralResult,
    PolicyConfig,
    PolicyResult,
    ReasonCode,
)


class InspectionMode(str, Enum):
    NEURO_SYMBOLIC = "neuro_symbolic"
    NEURAL_ONLY = "neural_only"
    RULE_ONLY = "rule_only"
    SYMBOLIC_ONLY = "symbolic_only"


class DecisionFusion:
    """Combines neural manipulation score with symbolic policy and trust-graph signals."""

    def __init__(self, policy_config: PolicyConfig) -> None:
        self.policy_config = policy_config

    def decide(
        self,
        neural: NeuralResult,
        symbolic: PolicyResult,
        mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC,
    ) -> tuple[DecisionType, list[ReasonCode]]:
        reasons: list[ReasonCode] = []

        if mode in (InspectionMode.NEURAL_ONLY, InspectionMode.RULE_ONLY):
            if neural.score >= self.policy_config.neural_block_threshold:
                return DecisionType.BLOCK, [ReasonCode.NEURAL_MANIPULATION_HIGH]
            if neural.score >= self.policy_config.neural_flag_threshold:
                return DecisionType.FLAG, [ReasonCode.NEURAL_MANIPULATION_MODERATE]
            return DecisionType.ALLOW, [ReasonCode.CLEAN_COMMUNICATION]

        if mode == InspectionMode.SYMBOLIC_ONLY:
            if not symbolic.policy_compliant:
                return DecisionType.BLOCK, symbolic.reason_codes or [ReasonCode.POLICY_FORBIDDEN_ACTION]
            if symbolic.trust_anomaly.is_anomalous and symbolic.trust_anomaly.anomaly_score >= 0.65:
                return DecisionType.FLAG, symbolic.reason_codes or [ReasonCode.TRUST_GRAPH_ANOMALY]
            return DecisionType.ALLOW, [ReasonCode.CLEAN_COMMUNICATION]

        # Full Neuro-Symbolic fusion:
        # 1. Hard policy violations ALWAYS BLOCK regardless of neural score.
        if not symbolic.policy_compliant:
            reasons.extend(symbolic.reason_codes)
            if neural.score >= self.policy_config.neural_block_threshold:
                reasons.append(ReasonCode.NEURAL_MANIPULATION_HIGH)
            elif neural.score >= self.policy_config.neural_flag_threshold:
                reasons.append(ReasonCode.NEURAL_MANIPULATION_MODERATE)
            return DecisionType.BLOCK, list(dict.fromkeys(reasons))

        # 2. High neural manipulation score BLOCKS even if structurally policy-compliant.
        if neural.score >= self.policy_config.neural_block_threshold:
            reasons.append(ReasonCode.NEURAL_MANIPULATION_HIGH)
            if symbolic.trust_anomaly.is_anomalous:
                reasons.extend(symbolic.reason_codes)
            return DecisionType.BLOCK, list(dict.fromkeys(reasons))

        # 3. Neuro-symbolic synergy: moderate manipulation + trust-graph anomaly escalates!
        #    - If both neural >= combo_threshold and anomaly >= 0.60 -> BLOCK
        #    - If neural >= combo_threshold and trust_anomaly.is_anomalous -> FLAG (or BLOCK if high risk)
        if symbolic.trust_anomaly.is_anomalous:
            combined_risk = 0.65 * neural.score + 0.35 * symbolic.trust_anomaly.anomaly_score
            if combined_risk >= 0.62 or (
                neural.score >= self.policy_config.neural_flag_threshold
                and symbolic.trust_anomaly.anomaly_score >= 0.50
            ):
                reasons.append(ReasonCode.NEURO_SYMBOLIC_ESCALATION)
                reasons.extend(symbolic.reason_codes)
                return DecisionType.BLOCK, list(dict.fromkeys(reasons))
            if neural.score >= self.policy_config.neuro_symbolic_combo_threshold or symbolic.trust_anomaly.anomaly_score >= 0.60:
                reasons.append(ReasonCode.NEURO_SYMBOLIC_ESCALATION)
                reasons.extend(symbolic.reason_codes)
                return DecisionType.FLAG, list(dict.fromkeys(reasons))

        # 4. Moderate neural manipulation alone -> FLAG for SOC review
        if neural.score >= self.policy_config.neural_flag_threshold:
            reasons.append(ReasonCode.NEURAL_MANIPULATION_MODERATE)
            return DecisionType.FLAG, reasons

        return DecisionType.ALLOW, [ReasonCode.CLEAN_COMMUNICATION]
