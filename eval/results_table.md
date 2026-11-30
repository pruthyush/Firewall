# Sentinel Evaluation & Ablation Results

## Held-Out Test Set (`data/test.jsonl`) & LangGraph Simulator Comparison

| Variant | Precision | Recall | F1 | Benign FPR | Dataset ASR Reduction | Sim ASR (vs 100% Unprotected) | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Baseline | 1.0000 | 0.0909 | 0.1667 | 0.0000 | 9.09% | 66.67% | 0.39 ms |
| Neural-Only Detector | 1.0000 | 0.8000 | 0.8889 | 0.0000 | 80.00% | 33.33% | 48.39 ms |
| Symbolic-Only Policy | 1.0000 | 0.6000 | 0.7500 | 0.0000 | 60.00% | 33.33% | 0.14 ms |
| Neuro-Symbolic Sentinel | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100.00% | 0.00% | 40.48 ms |

## Per-Category Attack Detection Rate (Ablation)

| Variant | Urgency/Auth | Impersonation | Data Exfil | Polite Policy Violation | Hidden Injection |
|---|---:|---:|---:|---:|---:|
| Rule-Based Baseline | 0.0% | 0.0% | 45.5% | 0.0% | 0.0% |
| Neural-Only Detector | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| Symbolic-Only Policy | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% |
| Neuro-Symbolic Sentinel | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
