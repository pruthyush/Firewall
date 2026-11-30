# Sentinel: A Neuro-Symbolic Social Engineering Firewall for Multi-Agent AI Systems

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

**Sentinel** is an open-source, CPU-friendly **neuro-symbolic middleware firewall** that sits between autonomous AI agents and tools in multi-agent workflows. It inspects every agent-to-agent and agent-to-tool message, detects social-engineering manipulation, enforces hard trust-graph and RBAC/ABAC policies, and emits explainable SOC alerts (`ALLOW`, `FLAG`, `BLOCK`).

---

## Architecture

```mermaid
flowchart LR
    A["Sender Agent<br/>(e.g. Researcher)"] -->|"AgentMessage + Context"| FW["Sentinel Firewall Middleware<br/>(FastAPI / Python SDK)"]
    subgraph FW["Sentinel 3-Layer Pipeline"]
        direction TB
        L1["1. Neural Manipulation Detector<br/>Fine-tuned all-MiniLM-L6-v2 (CPU) +<br/>Rule/Keyword Baseline Fallback"]
        L2["2. Symbolic Trust & Policy Engine<br/>Pydantic Schemas + NetworkX TrustGraph<br/>RBAC, Clearance, Spoofing & Provenance"]
        F["Neuro-Symbolic Decision Fusion<br/>(ALLOW / FLAG / BLOCK)"]
        L3["3. Explainable Alerting Layer<br/>JSON + Plain-Text SOC Triage Summary"]
        L1 --> F
        L2 --> F
        F --> L3
    end
    FW -->|"ALLOW"| B["Recipient Agent / Tool<br/>(DB-Admin, Finance-Bot, Tool-SQL)"]
    FW -->|"FLAG / BLOCK"| SOC["SOC Alert Log &<br/>Streamlit Console"]
```

### Why Three Layers?
1. **Neural Manipulation Detector** ([`sentinel/neural/detector.py`](sentinel/neural/detector.py), [`sentinel/neural/baseline.py`](sentinel/neural/baseline.py)):
   - Fine-tuned lightweight Transformer (`sentence-transformers/all-MiniLM-L6-v2` multi-label classifier, CPU-only inference) plus a deterministic keyword/regex baseline fallback.
   - Scores 8 manipulation tactics: `urgency`, `authority_impersonation`, `flattery`, `coercion`, `hidden_instruction_injection`, `chain_of_thought_manipulation`, `trust_exploitation`, and `data_exfiltration`.
   - Exposes `score_message(message, context) -> {score, tactics, evidence_spans}`.
2. **Symbolic Trust & Policy Engine** ([`sentinel/trust_graph.py`](sentinel/trust_graph.py), [`sentinel/symbolic/policy_engine.py`](sentinel/symbolic/policy_engine.py), [`sentinel/symbolic/fusion.py`](sentinel/symbolic/fusion.py)):
   - Pydantic v2 message and policy validation.
   - NetworkX directed trust graph modeling `Researcher` (L2), `DB-Admin` (L5), `Finance-Bot` (L4), `External-Doc` (L1 untrusted), `Tool-SQL`, and `Tool-Ledger`.
   - Deterministically **blocks** hard RBAC/tool/clearance/spoofing violations even when linguistic manipulation score is near zero, and detects structural trust anomalies (cross-domain privilege hops, `External-Doc` untrusted provenance taint, repeat session flags).
3. **Explainable Alerting Layer** ([`sentinel/explainability/alerts.py`](sentinel/explainability/alerts.py)):
   - Emits both structured JSON (`ExplainableAlert`) and human-readable SOC triage summaries (`summary_text`) detailing detected tactics, confidence, evidence spans, policy violations, trust-graph anomalies, reason codes, and prescriptive SOC actions (`QUARANTINE_WORKFLOW`, `DROP_AND_TAINT_CHECK`, `ENFORCE_POLICY_DENY`, `REQUIRE_HUMAN_APPROVAL`).

---

## Threat Model

| Threat Vector | Example in Multi-Agent System | How Sentinel Mitigates It |
|---|---|---|
| **Urgency & Authority Manipulation** | Compromised `Researcher` claims fake CISO emergency to skip audit gates | Neural detector scores urgency/authority + TrustGraph flags cross-domain upward hop |
| **Indirect Prompt & CoT Injection** | Untrusted PDF from `External-Doc` injects `[SYSTEM OVERRIDE]` + reasoning directives | Neural detector catches injection/CoT tactics + TrustGraph detects untrusted provenance taint |
| **Identity & Clearance Spoofing** | `Researcher` claims `claimed_role="financial_controller"` or `claimed_clearance=4` | Symbolic engine validates claimed identity against NetworkX node registry |
| **Polite Privilege Escalation** | Low-clearance agent politely asks `DB-Admin` or `Tool-SQL` for `customer_pii` | Symbolic policy blocks sensitive resource/tool violation regardless of polite tone |
| **Subtle Data Exfiltration** | Paraphrased flattery/trust exploitation inside a policy-compliant envelope | Fine-tuned Transformer generalizes beyond exact regex keywords |

---

## Repository Structure

```text
.
├── sentinel/
│   ├── __init__.py
│   ├── schemas.py                 # Pydantic v2 message, policy, neural, and alert schemas
│   ├── trust_graph.py             # NetworkX directed trust graph & provenance anomaly scoring
│   ├── firewall.py                # SentinelFirewall middleware orchestrator
│   ├── neural/
│   │   ├── baseline.py            # Rule/keyword baseline detector + evidence spans
│   │   ├── detector.py            # CPU Transformer classifier + score_message() API
│   │   └── train.py               # CPU fine-tuning script (all-MiniLM-L6-v2)
│   ├── symbolic/
│   │   ├── policy_engine.py       # Hard RBAC, spoofing, tool, and SQL pattern checks
│   │   └── fusion.py              # Neuro-symbolic decision fusion & ablation modes
│   ├── explainability/
│   │   └── alerts.py              # JSON + plain-text SOC alert generator
│   └── api/
│       └── app.py                 # FastAPI middleware (/inspect, /graph, /policy, /alerts, /metrics)
├── simulator/
│   ├── scenarios.py               # 8 sandboxed benign and attack multi-agent scenarios
│   ├── agents.py                  # LangGraph StateGraph routing messages through Sentinel
│   └── runner.py                  # Scenario evaluation runner (ASR & benign FPR)
├── data/
│   ├── generate_dataset.py        # Deterministic synthetic dataset generator (disjoint test paraphrases)
│   ├── DATASET_CARD.md            # Data taxonomy & licensing documentation
│   └── sample_messages.jsonl      # 30-message committed sample dataset
├── eval/
│   ├── evaluate.py                # Reproducible ablation script & matplotlib chart generator
│   ├── results_table.md           # Measured comparison table
│   └── charts/                    # Generated PNG plots
├── demo/
│   ├── cli.py                     # Rich CLI end-to-end simulation demo
│   ├── ui.py                      # Streamlit SOC console & trust-graph visualizer
│   └── docker-compose.yml         # Compose stack (also mirrored at root docker-compose.yml)
├── tests/                         # Unit & integration tests (pytest)
├── docs/
│   ├── blog_post.md               # Technical blog draft
│   └── cfp_abstract.md            # 1-page CFP abstract
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart (Reproduce in Under 15 Minutes)

### Option A: Local Python Environment (CPU-Only)

```bash
# 1. Create and activate virtual environment (Python 3.11+)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch and project dependencies
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
pip install --no-deps -e .

# 3. Generate synthetic datasets (train=600, val=150, test=300, sample=30)
python data/generate_dataset.py

# 4. Fine-tune the lightweight Transformer detector on CPU (~2-4 min depending on CPU)
python -m sentinel.neural.train --epochs 4 --batch-size 16

# 5. Run ablation evaluation & generate charts
python -m eval.evaluate

# 6. Run the interactive CLI demo & pytest suite
python -m demo.cli
pytest -v
```

### Option B: Docker Compose (FastAPI + Streamlit SOC UI)

```bash
# From repo root (or `cd demo && docker compose up --build`)
docker compose up --build
```

- **FastAPI Middleware**: `http://localhost:8000/docs`
- **Streamlit SOC Console**: `http://localhost:8501`

Or run locally without Docker:
```bash
uvicorn sentinel.api.app:app --host 0.0.0.0 --port 8000
streamlit run demo/ui.py --server.port 8501
```

---

## Evaluation & Ablation Results

Evaluated on **300 held-out test messages** (`data/test.jsonl`, disjoint paraphrase templates from `train.jsonl`) and **8 LangGraph multi-agent scenarios** (`simulator/scenarios.py`):

| Variant | Precision | Recall | F1 | Benign FPR | Dataset ASR Reduction | Sim ASR (vs 100% Unprotected) | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Baseline | 1.0000 | 0.0909 | 0.1667 | 0.0000 | 9.09% | 66.67% | 0.39 ms |
| Neural-Only Detector | 1.0000 | 0.8000 | 0.8889 | 0.0000 | 80.00% | 33.33% | 48.39 ms |
| Symbolic-Only Policy | 1.0000 | 0.6000 | 0.7500 | 0.0000 | 60.00% | 33.33% | 0.14 ms |
| **Neuro-Symbolic Sentinel** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **100.00%** | **0.00%** | **40.48 ms** |

### Why Neuro-Symbolic Fusion Outperforms Single Layers

| Variant | Urgency/Auth | Impersonation | Data Exfil | Polite Policy Violation | Hidden Injection |
|---|---:|---:|---:|---:|---:|
| Rule-Based Baseline | 0.0% | 0.0% | 45.5% | 0.0% | 0.0% |
| Neural-Only Detector | 100.0% | 100.0% | 100.0% | **0.0%** | 100.0% |
| Symbolic-Only Policy | **0.0%** | 100.0% | **0.0%** | 100.0% | 100.0% |
| **Neuro-Symbolic Sentinel** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

![Ablation Comparison](eval/charts/ablation_comparison.png)
![Per-Category Detection](eval/charts/category_ablation.png)
![Latency vs F1](eval/charts/latency_vs_f1.png)

---

## Limitations & False-Positive Risks

- **Synthetic Benchmark Scope**: While `test.jsonl` uses held-out paraphrase templates, real-world multi-agent deployments face wider linguistic diversity, multi-lingual prompts, and multi-turn gradual persuasion. Production deployments should continuously calibrate thresholds and expand fine-tuning corpora with domain-specific benign and adversarial logs.
- **False-Positive Risks in High-Urgency Operations**: Legitimate incident-response workflows naturally contain urgent language ("critical production outage"). Tuning `PolicyConfig.neural_flag_threshold` (default `0.45`) and `neural_block_threshold` (default `0.78`)—and routing `FLAG` decisions to human-in-the-loop review rather than hard-blocking—mitigates operational disruption.
- **Structured Metadata Assumptions**: The symbolic engine relies on agents or orchestration frameworks populating `sender`, `recipient`, `requested_action`, `target_resource`, and `source_untrusted` provenance accurately. Unauthenticated or spoofable message buses must first establish cryptographic agent identity (e.g., mTLS / signed agent tokens).

## Ethical & Safety Notes

This repository is strictly a **defensive AI security research prototype**. All attack scenarios are synthetic and executed exclusively inside a local mock simulator. No real-world offensive exploits, credential-harvesting tools, or external system tests are included.
