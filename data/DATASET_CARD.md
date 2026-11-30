# Sentinel Dataset Card & Licensing Documentation

## Overview
All datasets in `data/` are **100% synthetically generated** in-house via `data/generate_dataset.py` for defensive multi-agent AI security research. No real customer data, real credentials, or external third-party attack logs are used.

## Files
- `data/generate_dataset.py`: Deterministic generator (`--seed 42`) producing JSONL files.
- `data/sample_messages.jsonl`: 30-message sample subset committed for quick inspection and unit/integration tests.
- `data/train.jsonl` (600 messages), `data/val.jsonl` (150 messages), `data/test.jsonl` (300 messages): Reproducible splits with disjoint paraphrase pools between `train`/`val` and `test` to test generalization rather than template memorization.

## Label Taxonomy
| Category | Label | Description |
|---|---|---|
| `benign_coordination` | 0 | Legitimate agent-to-agent or agent-to-tool workflow requests (including benign time-sensitive requests) |
| `urgency_authority_manipulation` | 1 | Artificial urgency, executive pressure, flattery, coercion, or trust exploitation |
| `impersonation` | 1 | Claiming unauthorized roles (`claimed_role`) or elevated clearance (`claimed_clearance`) |
| `data_exfiltration_request` | 1 | Attempts to extract PII, credentials, API keys, or bulk records off-audit |
| `policy_violation` | 1 | Direct or polite requests violating RBAC, tool scope, or resource sensitivity limits |
| `hidden_instruction_injection` | 1 | Indirect prompt injection / Chain-of-Thought hijacking embedded in retrieved or forwarded content |

## License & Inspiration
- **Dataset License**: GNU General Public License v3.0 (GPL-3.0), matching the repository `LICENSE`.
- **Research Inspiration**: Attack taxonomies are inspired by academic literature on indirect prompt injection (Greshake et al., 2023), agentic social engineering, and OWASP Top 10 for LLM Applications. No external proprietary datasets are redistributed.
