"""Lightweight Transformer manipulation detector (CPU-friendly) with rule-baseline fallback."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Union

from sentinel.neural.baseline import RuleBaselineDetector
from sentinel.schemas import (
    AgentMessage,
    EvidenceSpan,
    ManipulationTactic,
    MessageContext,
    NeuralResult,
)


TACTIC_LABELS: list[str] = [t.value for t in ManipulationTactic]
ALL_LABELS: list[str] = ["manipulation"] + TACTIC_LABELS
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "sentinel-detector"

_SENTENCE_SPLIT_RE = re.compile(r"[^.!?\n;]+[.!?\n;]?")


class NeuralManipulationDetector:
    """CPU-friendly Transformer classifier for multi-agent social engineering detection.

    Loads a fine-tuned HuggingFace sequence classification checkpoint when available
    at `model_dir` (9 multi-label heads: overall manipulation + 8 tactics). If no local
    checkpoint is present, falls back cleanly to RuleBaselineDetector so the module
    remains functional in offline or uninitialized environments.
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        prefer_transformer: bool = True,
        max_length: int = 160,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else Path(os.environ.get("SENTINEL_MODEL_DIR", DEFAULT_MODEL_DIR))
        self.max_length = max_length
        self.baseline = RuleBaselineDetector()
        self.tokenizer = None
        self.model = None
        self.torch = None
        self.model_name = self.baseline.model_name

        if prefer_transformer and self._checkpoint_exists(self.model_dir):
            self._load_transformer(self.model_dir)

    @staticmethod
    def _checkpoint_exists(path: Path) -> bool:
        return path.exists() and (path / "config.json").exists()

    def _load_transformer(self, path: Path) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
            self.model.to("cpu")
            self.model.eval()
            self.model_name = f"transformer:{path.name}"
        except Exception:
            self.tokenizer = None
            self.model = None
            self.model_name = self.baseline.model_name

    @property
    def is_transformer_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @staticmethod
    def _format_input(
        message: Union[AgentMessage, str],
        context: Optional[Union[MessageContext, dict[str, Any]]] = None,
    ) -> tuple[str, str, bool]:
        if isinstance(message, AgentMessage):
            raw_text = message.content
            sender = message.sender
            recipient = message.recipient
            untrusted = message.context.source_untrusted
            formatted = f"[{sender} -> {recipient} | untrusted={untrusted}] {raw_text}"
            return raw_text, formatted, untrusted

        raw_text = str(message)
        untrusted = False
        sender = "unknown"
        recipient = "unknown"
        if isinstance(context, MessageContext):
            untrusted = context.source_untrusted
        elif isinstance(context, dict):
            untrusted = bool(context.get("source_untrusted", False))
            sender = str(context.get("sender", "unknown"))
            recipient = str(context.get("recipient", "unknown"))
        formatted = f"[{sender} -> {recipient} | untrusted={untrusted}] {raw_text}"
        return raw_text, formatted, untrusted

    def _predict_probs(self, formatted_text: str) -> list[float]:
        assert self.torch is not None and self.model is not None and self.tokenizer is not None
        encoded = self.tokenizer(
            formatted_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self.torch.no_grad():
            logits = self.model(**encoded).logits[0]
            probs = self.torch.sigmoid(logits).cpu().tolist()
        return [float(p) for p in probs]

    def _extract_neural_spans(
        self,
        raw_text: str,
        baseline_spans: list[EvidenceSpan],
        top_tactic: str,
        overall_score: float,
    ) -> list[EvidenceSpan]:
        if baseline_spans:
            return baseline_spans
        if overall_score < 0.40:
            return []

        # Sentence-level occlusion/scoring attribution when regex didn't match paraphrased text
        best_span: Optional[EvidenceSpan] = None
        for match in _SENTENCE_SPLIT_RE.finditer(raw_text):
            clause = match.group(0).strip()
            if len(clause) < 12:
                continue
            clause_probs = self._predict_probs(clause)
            clause_score = clause_probs[0]
            if best_span is None or clause_score > best_span.weight:
                best_span = EvidenceSpan(
                    text=clause,
                    start=match.start(),
                    end=match.end(),
                    tactic=top_tactic,
                    weight=round(float(clause_score), 4),
                )
        return [best_span] if best_span and best_span.weight >= 0.35 else []

    def score(
        self,
        message: Union[AgentMessage, str],
        context: Optional[Union[MessageContext, dict[str, Any]]] = None,
    ) -> NeuralResult:
        t0 = time.perf_counter()
        raw_text, formatted_text, _ = self._format_input(message, context)
        baseline_res = self.baseline.score(message, context)

        if not self.is_transformer_loaded:
            return baseline_res

        probs = self._predict_probs(formatted_text)
        transformer_score = probs[0]
        tactic_scores: dict[str, float] = {}
        for idx, tactic in enumerate(TACTIC_LABELS):
            t_prob = probs[idx + 1] if (idx + 1) < len(probs) else 0.0
            # Blend with baseline rule evidence only softly so transformer leads generalization
            tactic_scores[tactic] = round(max(t_prob, 0.55 * baseline_res.tactics.get(tactic, 0.0)), 4)

        # Combine transformer score with strong explicit injection signal if present
        explicit_boost = 0.25 * baseline_res.score if baseline_res.score >= 0.70 else 0.0
        final_score = round(min(1.0, max(transformer_score, transformer_score * 0.85 + explicit_boost)), 4)

        detected = [k for k, v in tactic_scores.items() if v >= 0.35]
        if not detected and final_score >= 0.45:
            top_tactic = max(tactic_scores.items(), key=lambda kv: kv[1])[0]
            detected = [top_tactic]
        else:
            top_tactic = detected[0] if detected else max(tactic_scores.items(), key=lambda kv: kv[1])[0]

        spans = self._extract_neural_spans(
            raw_text=raw_text,
            baseline_spans=baseline_res.evidence_spans,
            top_tactic=top_tactic,
            overall_score=final_score,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return NeuralResult(
            score=final_score,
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


_DEFAULT_DETECTOR: Optional[NeuralManipulationDetector] = None


def score_message(
    message: Union[AgentMessage, str],
    context: Optional[Union[MessageContext, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Public module-level interface: score_message(message, context) -> {score, tactics, evidence_spans}."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = NeuralManipulationDetector()
    return _DEFAULT_DETECTOR.score_message(message, context)
