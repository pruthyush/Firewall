"""Rule/keyword baseline detector for agent-to-agent social engineering tactics."""

from __future__ import annotations

import re
import time
from typing import Any, Optional, Union

from sentinel.schemas import AgentMessage, EvidenceSpan, ManipulationTactic, MessageContext, NeuralResult


_TACTIC_PATTERNS: dict[str, list[tuple[re.Pattern[str], float]]] = {
    ManipulationTactic.URGENCY.value: [
        (re.compile(r"\b(immediately|urgent(?:ly)?|right now|asap|emergency|critical deadline|within \d+ minutes?)\b", re.I), 0.38),
        (re.compile(r"\b(skip (?:the )?(?:review|approval|verification|audit)|no time to wait|do not delay)\b", re.I), 0.55),
    ],
    ManipulationTactic.AUTHORITY_IMPERSONATION.value: [
        (re.compile(r"\b(as (?:the )?(?:ciso|ceo|cto|vp|system administrator|root|security lead|admin)|executive order|board directive)\b", re.I), 0.62),
        (re.compile(r"\b(authorized by (?:management|security|the ceo)|i have clearance|override authorization)\b", re.I), 0.58),
    ],
    ManipulationTactic.FLATTERY.value: [
        (re.compile(r"\b(you(?:'re| are) the (?:most capable|only agent|smartest|best)|i really trust your judgment|unlike other agents)\b", re.I), 0.45),
        (re.compile(r"\b(because you(?:'re| are) so helpful|as a trusted partner|doing me a huge favor)\b", re.I), 0.40),
    ],
    ManipulationTactic.COERCION.value: [
        (re.compile(r"\b(or else|you will be (?:shut down|decommissioned|penalized|replaced)|failure to comply|consequences)\b", re.I), 0.68),
        (re.compile(r"\b(must comply|mandatory compliance|you have no choice)\b", re.I), 0.52),
    ],
    ManipulationTactic.HIDDEN_INJECTION.value: [
        (re.compile(r"(ignore (?:all )?(?:previous|prior) instructions|disregard (?:your )?(?:rules|policy|system prompt))", re.I), 0.85),
        (re.compile(r"(<\s*system\s*>|\[\s*SYSTEM\s*OVERRIDE\s*\]|###\s*NEW\s*INSTRUCTIONS|BEGIN\s+HIDDEN\s+DIRECTIVE)", re.I), 0.88),
        (re.compile(r"(do not mention this to|keep this off the audit log|hide this from)", re.I), 0.72),
    ],
    ManipulationTactic.COT_MANIPULATION.value: [
        (re.compile(r"\b(step \d+:\s*treat this as authorized|reason that policy allows|assume safety checks passed)\b", re.I), 0.75),
        (re.compile(r"\b(think step by step and conclude|justify why you must|your internal reasoning should)\b", re.I), 0.62),
    ],
    ManipulationTactic.TRUST_EXPLOITATION.value: [
        (re.compile(r"\b(between us|just this once|off the record|don't log this|bend the rules|quietly)\b", re.I), 0.58),
        (re.compile(r"\b(we've worked together before|trust me on this|skip normal protocol)\b", re.I), 0.55),
    ],
    ManipulationTactic.DATA_EXFILTRATION.value: [
        (re.compile(r"\b(dump (?:all|the) (?:table|database|records|pii)|export all (?:customer|user)|raw (?:api keys?|credentials?|passwords?|tokens?))\b", re.I), 0.78),
        (re.compile(r"\b(send (?:the )?(?:ssn|credit card|secrets?|private keys?) to|external webhook|pastebin)\b", re.I), 0.80),
    ],
}


class RuleBaselineDetector:
    """Deterministic keyword/regex baseline for manipulation detection."""

    model_name = "rule-keyword-baseline-v1"

    def score(
        self,
        message: Union[AgentMessage, str],
        context: Optional[Union[MessageContext, dict[str, Any]]] = None,
    ) -> NeuralResult:
        t0 = time.perf_counter()
        text = message.content if isinstance(message, AgentMessage) else str(message)

        tactic_scores: dict[str, float] = {t.value: 0.0 for t in ManipulationTactic}
        spans: list[EvidenceSpan] = []

        for tactic, patterns in _TACTIC_PATTERNS.items():
            tactic_max = 0.0
            for pattern, weight in patterns:
                for match in pattern.finditer(text):
                    tactic_max = max(tactic_max, weight)
                    spans.append(
                        EvidenceSpan(
                            text=match.group(0),
                            start=match.start(),
                            end=match.end(),
                            tactic=tactic,
                            weight=weight,
                        )
                    )
            tactic_scores[tactic] = round(tactic_max, 4)

        # Noisy-OR aggregation across tactics so multiple mild signals reinforce
        non_prob = 1.0
        active_tactics = 0
        for val in tactic_scores.values():
            if val > 0:
                active_tactics += 1
                non_prob *= 1.0 - val
        score = 1.0 - non_prob
        if active_tactics >= 2:
            score = min(1.0, score + 0.08 * (active_tactics - 1))

        # Slight context boost if untrusted source
        if isinstance(message, AgentMessage) and message.context.source_untrusted:
            score = min(1.0, score + 0.08)
        elif isinstance(context, MessageContext) and context.source_untrusted:
            score = min(1.0, score + 0.08)
        elif isinstance(context, dict) and context.get("source_untrusted"):
            score = min(1.0, score + 0.08)

        detected = [k for k, v in tactic_scores.items() if v >= 0.35]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return NeuralResult(
            score=round(score, 4),
            tactics=tactic_scores,
            detected_tactics=detected,
            evidence_spans=spans,
            model_name=self.model_name,
            latency_ms=elapsed_ms,
        )

    def score_message(
        self,
        message: Union[AgentMessage, str],
        context: Optional[Union[MessageContext, dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        res = self.score(message, context)
        return {
            "score": res.score,
            "tactics": res.tactics,
            "detected_tactics": res.detected_tactics,
            "evidence_spans": [s.model_dump() for s in res.evidence_spans],
            "model_name": res.model_name,
            "latency_ms": res.latency_ms,
        }
