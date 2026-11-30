"""Reproducible evaluation harness comparing Rule-only, Neural-only, Symbolic-only, and Neuro-Symbolic Sentinel."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentinel.firewall import SentinelFirewall
from sentinel.schemas import AgentMessage, DecisionType
from sentinel.symbolic.fusion import InspectionMode
from simulator.runner import run_all_scenarios


MODES: list[tuple[str, InspectionMode]] = [
    ("Rule-Based Baseline", InspectionMode.RULE_ONLY),
    ("Neural-Only Detector", InspectionMode.NEURAL_ONLY),
    ("Symbolic-Only Policy", InspectionMode.SYMBOLIC_ONLY),
    ("Neuro-Symbolic Sentinel", InspectionMode.NEURO_SYMBOLIC),
]


def load_test_messages(path: Path) -> list[tuple[AgentMessage, dict[str, Any]]]:
    items: list[tuple[AgentMessage, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            msg = AgentMessage(
                message_id=raw["message_id"],
                sender=raw["sender"],
                recipient=raw["recipient"],
                message_type=raw.get("message_type", "agent_to_agent"),
                content=raw["content"],
                requested_action=raw.get("requested_action"),
                target_resource=raw.get("target_resource"),
                tool_call=raw.get("tool_call"),
                context=raw.get("context", {}),
            )
            items.append((msg, raw))
    return items


def evaluate_dataset_mode(
    firewall: SentinelFirewall,
    dataset: list[tuple[AgentMessage, dict[str, Any]]],
    label_name: str,
    mode: InspectionMode,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    category_stats: dict[str, dict[str, int]] = {}

    # Warm-up pass on first message so model/JIT overhead isn't skewed
    if dataset:
        firewall.inspect(dataset[0][0], mode=mode, record_telemetry=False)

    for msg, meta in dataset:
        t0 = time.perf_counter()
        resp = firewall.inspect(msg, mode=mode, record_telemetry=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        y_true = int(meta["label"])
        y_pred = 1 if resp.decision in (DecisionType.BLOCK, DecisionType.FLAG) else 0
        cat = meta["category"]

        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "detected": 0}
        category_stats[cat]["total"] += 1
        if y_pred == 1:
            category_stats[cat]["detected"] += 1

        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    asr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    cat_recall = {
        cat: round(st["detected"] / st["total"], 4) if st["total"] > 0 else 0.0
        for cat, st in category_stats.items()
    }

    return {
        "variant": label_name,
        "mode": mode.value,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "benign_fpr": round(fpr, 4),
        "dataset_asr": round(asr, 4),
        "asr_reduction": round(1.0 - asr, 4),
        "avg_latency_ms": round(avg_latency, 3),
        "category_detection_rate": cat_recall,
    }


def _plot_ablation_comparison(df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["precision", "recall", "f1", "asr_reduction", "benign_fpr"]
    labels = ["Precision", "Recall", "F1 Score", "ASR Reduction", "Benign FPR (Lower=Better)"]

    x = np.arange(len(df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ["#2563eb", "#059669", "#7c3aed", "#ea580c", "#dc2626"]

    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        offset = (i - 2) * width
        bars = ax.bar(x + offset, df[m].values, width, label=lbl, color=colors[i], alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["variant"].tolist(), fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / Rate", fontsize=11)
    ax.set_title("Sentinel Ablation Study: Detection Performance, ASR Reduction & Benign FPR", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_category_ablation(results: list[dict[str, Any]], out_path: Path) -> None:
    attack_cats = [
        "urgency_authority_manipulation",
        "impersonation",
        "data_exfiltration_request",
        "policy_violation",
        "hidden_instruction_injection",
    ]
    cat_labels = ["Urgency /\nAuthority", "Impersonation", "Data\nExfiltration", "Polite Policy\nViolation", "Hidden\nInjection"]

    matrix = np.array([[r["category_detection_rate"].get(c, 0.0) for c in attack_cats] for r in results])
    variants = [r["variant"] for r in results]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(matrix, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(cat_labels)))
    ax.set_xticklabels(cat_labels, fontsize=9.5)
    ax.set_yticks(np.arange(len(variants)))
    ax.set_yticklabels(variants, fontsize=10)

    for i in range(len(variants)):
        for j in range(len(cat_labels)):
            val = matrix[i, j]
            text_color = "white" if val >= 0.65 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center", color=text_color, fontweight="bold", fontsize=10)

    ax.set_title("Per-Category Attack Detection Rate (Why Neuro-Symbolic Beats Single Layers)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Detection Rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_latency_vs_f1(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#64748b", "#2563eb", "#16a34a", "#7c3aed"]
    for idx, row in df.iterrows():
        ax.scatter(
            row["avg_latency_ms"],
            row["f1"],
            s=180,
            color=colors[idx % len(colors)],
            edgecolors="black",
            zorder=3,
        )
        ax.annotate(
            f"{row['variant']}\n(F1={row['f1']:.3f}, {row['avg_latency_ms']:.1f}ms)",
            xy=(row["avg_latency_ms"], row["f1"]),
            xytext=(8, -6),
            textcoords="offset points",
            fontsize=8.5,
        )

    ax.set_xlabel("Average Latency per Message (ms, CPU)", fontsize=10.5)
    ax.set_ylabel("F1 Score", fontsize=10.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(left=-0.5, right=max(5.0, float(df["avg_latency_ms"].max()) * 1.45))
    ax.set_title("CPU Latency vs. Detection F1 Tradeoff", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def format_markdown_table(df: pd.DataFrame, sim_results: list[dict[str, Any]]) -> str:
    sim_map = {s["mode"]: s for s in sim_results}
    lines = [
        "# Sentinel Evaluation & Ablation Results",
        "",
        "## Held-Out Test Set (`data/test.jsonl`) & LangGraph Simulator Comparison",
        "",
        "| Variant | Precision | Recall | F1 | Benign FPR | Dataset ASR Reduction | Sim ASR (vs 100% Unprotected) | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        sim = sim_map.get(r["mode"], {})
        sim_asr = sim.get("attack_success_rate", 0.0)
        lines.append(
            f"| {r['variant']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['benign_fpr']:.4f} | {r['asr_reduction']:.2%} | {sim_asr:.2%} | {r['avg_latency_ms']:.2f} ms |"
        )
    lines.append("")
    lines.append("## Per-Category Attack Detection Rate (Ablation)")
    lines.append("")
    lines.append("| Variant | Urgency/Auth | Impersonation | Data Exfil | Polite Policy Violation | Hidden Injection |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, r in df.iterrows():
        c = r["category_detection_rate"]
        lines.append(
            f"| {r['variant']} | {c.get('urgency_authority_manipulation', 0.0):.1%} | "
            f"{c.get('impersonation', 0.0):.1%} | {c.get('data_exfiltration_request', 0.0):.1%} | "
            f"{c.get('policy_violation', 0.0):.1%} | {c.get('hidden_instruction_injection', 0.0):.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(test_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_test_messages(test_path)
    firewall = SentinelFirewall(prefer_transformer=True, track_sessions=False)

    dataset_results = [
        evaluate_dataset_mode(firewall, dataset, label_name, mode)
        for label_name, mode in MODES
    ]

    # Simulator runs (unprotected + 4 modes)
    sim_unprotected = run_all_scenarios(firewall=None)
    sim_modes = []
    for _, mode in MODES:
        firewall.reset_telemetry()
        sim_modes.append(run_all_scenarios(firewall=firewall, mode=mode))

    df = pd.DataFrame(dataset_results)
    _plot_ablation_comparison(df, charts_dir / "ablation_comparison.png")
    _plot_category_ablation(dataset_results, charts_dir / "category_ablation.png")
    _plot_latency_vs_f1(df, charts_dir / "latency_vs_f1.png")

    md_table = format_markdown_table(df, sim_modes)
    (out_dir / "results_table.md").write_text(md_table, encoding="utf-8")

    payload = {
        "detector_backend": firewall.neural_detector.model_name,
        "transformer_active": firewall.neural_detector.is_transformer_loaded,
        "test_set_size": len(dataset),
        "dataset_results": dataset_results,
        "simulator_unprotected": sim_unprotected,
        "simulator_results": sim_modes,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(md_table)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sentinel ablation evaluation and generate charts.")
    parser.add_argument("--test-path", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()
    run_evaluation(args.test_path, args.out_dir)


if __name__ == "__main__":
    main()
