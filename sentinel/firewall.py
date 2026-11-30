"""High-level SentinelFirewall middleware orchestrating neural, symbolic, and alerting layers."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

from sentinel.explainability.alerts import build_explainable_alert
from sentinel.neural.baseline import RuleBaselineDetector
from sentinel.neural.detector import NeuralManipulationDetector
from sentinel.schemas import (
    AgentMessage,
    DecisionType,
    ExplainableAlert,
    InspectionResponse,
    NeuralResult,
    PolicyConfig,
)
from sentinel.symbolic.fusion import DecisionFusion, InspectionMode
from sentinel.symbolic.policy_engine import SymbolicPolicyEngine
from sentinel.trust_graph import TrustGraph


class SentinelFirewall:
    """Deployable middleware firewall for multi-agent and agent-to-tool traffic."""

    def __init__(
        self,
        policy: Optional[PolicyConfig] = None,
        prefer_transformer: bool = True,
        model_dir: Optional[str] = None,
        track_sessions: bool = True,
    ) -> None:
        self.trust_graph = TrustGraph(policy=policy)
        self.policy_engine = SymbolicPolicyEngine(trust_graph=self.trust_graph)
        self.neural_detector = NeuralManipulationDetector(
            model_dir=model_dir,
            prefer_transformer=prefer_transformer,
        )
        self.rule_baseline = RuleBaselineDetector()
        self.fusion = DecisionFusion(policy_config=self.trust_graph.policy)
        self.track_sessions = track_sessions

        self._session_flags: dict[str, int] = defaultdict(int)
        self._alerts: list[ExplainableAlert] = []
        self._stats: dict[str, float] = {
            "total_inspected": 0,
            "allowed": 0,
            "flagged": 0,
            "blocked": 0,
            "total_latency_ms": 0.0,
        }

    def inspect(
        self,
        message: AgentMessage,
        mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC,
        record_telemetry: bool = True,
    ) -> InspectionResponse:
        t0 = time.perf_counter()

        # Enrich message context with tracked workflow session flags if enabled
        msg_to_eval = message
        if self.track_sessions and message.context.session_flags == 0:
            prior = self._session_flags.get(message.context.workflow_id, 0)
            if prior > 0:
                msg_to_eval = message.model_copy(
                    update={"context": message.context.model_copy(update={"session_flags": prior})}
                )

        if mode == InspectionMode.RULE_ONLY:
            neural_res = self.rule_baseline.score(msg_to_eval, msg_to_eval.context)
        elif mode == InspectionMode.SYMBOLIC_ONLY:
            neural_res = NeuralResult(score=0.0, model_name="disabled-in-symbolic-only")
        else:
            neural_res = self.neural_detector.score(msg_to_eval, msg_to_eval.context)

        symbolic_res = self.policy_engine.evaluate(msg_to_eval)
        decision, reason_codes = self.fusion.decide(neural_res, symbolic_res, mode=mode)
        alert = build_explainable_alert(
            message=msg_to_eval,
            decision=decision,
            reason_codes=reason_codes,
            neural=neural_res,
            symbolic=symbolic_res,
        )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if record_telemetry:
            self._stats["total_inspected"] += 1
            self._stats["total_latency_ms"] += total_ms
            if decision == DecisionType.ALLOW:
                self._stats["allowed"] += 1
            elif decision == DecisionType.FLAG:
                self._stats["flagged"] += 1
                self._session_flags[msg_to_eval.context.workflow_id] += 1
            else:
                self._stats["blocked"] += 1
                self._session_flags[msg_to_eval.context.workflow_id] += 1

            if alert is not None:
                self._alerts.append(alert)
                if len(self._alerts) > 500:
                    self._alerts = self._alerts[-500:]

        return InspectionResponse(
            message_id=msg_to_eval.message_id,
            decision=decision,
            reason_codes=reason_codes,
            neural=neural_res,
            symbolic=symbolic_res,
            alert=alert,
            total_latency_ms=total_ms,
            mode=mode.value,
        )

    def get_alerts(self, limit: int = 50) -> list[ExplainableAlert]:
        return list(reversed(self._alerts[-limit:]))

    def get_metrics(self) -> dict[str, float | int | str]:
        total = int(self._stats["total_inspected"])
        avg_lat = round(self._stats["total_latency_ms"] / total, 3) if total > 0 else 0.0
        return {
            "total_inspected": total,
            "allowed": int(self._stats["allowed"]),
            "flagged": int(self._stats["flagged"]),
            "blocked": int(self._stats["blocked"]),
            "avg_latency_ms": avg_lat,
            "detector_backend": self.neural_detector.model_name,
            "transformer_active": self.neural_detector.is_transformer_loaded,
        }

    def reset_telemetry(self) -> None:
        self._session_flags.clear()
        self._alerts.clear()
        self._stats = {
            "total_inspected": 0,
            "allowed": 0,
            "flagged": 0,
            "blocked": 0,
            "total_latency_ms": 0.0,
        }
