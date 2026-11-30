# 1-Page CFP Abstract (DEF CON AI Village / Black Hat Arsenal / BSides)

**Title:** Sentinel: A Neuro-Symbolic Social Engineering Firewall for Multi-Agent AI Systems

**Track / Format:** Tool Demo / Defensive AI Security Research (25–45 min talk + live open-source demo)

## Problem Statement
Modern enterprise AI architectures increasingly rely on autonomous multi-agent workflows—for example, a low-privilege `Researcher` agent ingesting external documents and coordinating with privileged `Finance-Bot` and `DB-Admin` agents. While security teams invest heavily in perimeter guardrails for user-to-LLM inputs, inter-agent and agent-to-tool communication channels frequently remain implicit trust zones. Consequently, an attacker who plants an indirect prompt injection in an external document or compromises one worker agent can socially engineer downstream privileged agents using urgency, authority impersonation, flattery, coercion, or Chain-of-Thought hijacking.

Purely neural detectors struggle with polite privilege escalations and brittle thresholds, while purely symbolic RBAC policies cannot detect natural-language persuasion inside otherwise policy-compliant API envelopes.

## Architecture & Technical Innovation
We present **Sentinel**, an open-source (GPL-3.0), CPU-friendly neuro-symbolic middleware firewall that inspects every agent-to-agent and agent-to-tool message across three layers:

1. **Neural Manipulation Detector:** A lightweight fine-tuned Transformer classifier (paired with a deterministic rule/keyword baseline for comparison and offline fallback) that scores eight manipulation tactics (`urgency`, `authority_impersonation`, `flattery`, `coercion`, `hidden_instruction_injection`, `chain_of_thought_manipulation`, `trust_exploitation`, `data_exfiltration`) and extracts exact evidence spans via a clean `score_message(message, context)` Python API.
2. **Symbolic Trust & Policy Engine:** A Pydantic v2 schema validator and NetworkX directed trust graph defining agent roles, clearance levels, allowed actions, sensitive resources, and tool permissions. It deterministically blocks hard policy or identity-spoofing violations regardless of neural score, and detects cross-domain privilege hops and untrusted provenance taint (e.g., messages originating from `External-Doc`).
3. **Neuro-Symbolic Decision Fusion & Explainable SOC Alerting:** Combines neural risk, policy compliance, and trust-graph anomaly scores into `ALLOW`, `FLAG`, or `BLOCK` decisions with structured reason codes, JSON alerts, and SOC-ready triage summaries prescribing actionable responses (`QUARANTINE_WORKFLOW`, `DROP_AND_TAINT_CHECK`, `ENFORCE_POLICY_DENY`).

## Evaluation & Live Demo
We evaluate Sentinel on a reproducible synthetic benchmark (with disjoint paraphrase templates between train and test splits) and a sandboxed LangGraph multi-agent simulator comparing Rule-Based, Neural-Only, Symbolic-Only, and Neuro-Symbolic configurations across Attack Success Rate (ASR) reduction, Benign False Positive Rate (FPR), Precision/Recall/F1, and CPU latency.

Attendees will see a live Dockerized FastAPI + Streamlit SOC console intercepting simulated indirect prompt injections, fake CISO urgency attacks, and polite RBAC violations in real time, while permitting legitimate multi-agent coordination with sub-20ms CPU overhead.

## Takeaways for Practitioners
- Treat inter-agent edges as zero-trust boundaries modeled explicitly as directed trust graphs.
- Combine semantic manipulation classifiers with deterministic policy engines to close blind spots in both paradigms.
- Emit structured, evidence-backed SOC alerts so security operations teams can audit and triage autonomous AI workflows.
