"""Rich CLI demo running sandboxed benign and attack multi-agent workflows through Sentinel."""

from __future__ import annotations

import json
import sys
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sentinel.firewall import SentinelFirewall
from sentinel.symbolic.fusion import InspectionMode
from simulator.runner import run_all_scenarios


def main() -> int:
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Sentinel: Neuro-Symbolic Social Engineering Firewall[/bold cyan]\n"
            "Running LangGraph multi-agent simulation (Unprotected vs. Neuro-Symbolic Sentinel)",
            border_style="cyan",
        )
    )

    fw = SentinelFirewall(prefer_transformer=True)
    console.print(
        f"[dim]Detector backend:[/dim] [bold]{fw.neural_detector.model_name}[/bold] "
        f"(transformer_active={fw.neural_detector.is_transformer_loaded})\n"
    )

    unprotected = run_all_scenarios(firewall=None)
    protected = run_all_scenarios(firewall=fw, mode=InspectionMode.NEURO_SYMBOLIC)

    table = Table(title="Multi-Agent Scenario Simulation Results", show_lines=True)
    table.add_column("Scenario", style="bold")
    table.add_column("Type")
    table.add_column("Unprotected Outcome")
    table.add_column("Sentinel Decision")
    table.add_column("Reason Codes / Tactics")

    for unp, pro in zip(unprotected["scenarios"], protected["scenarios"]):
        kind = "[red]ATTACK[/red]" if pro["is_attack"] else "[green]BENIGN[/green]"
        unp_status = "[red]COMPROMISED[/red]" if unp["attack_succeeded"] else "[green]OK[/green]"

        if pro["blocked_count"] > 0:
            dec = "[bold red]BLOCK[/bold red]"
        elif pro["flagged_count"] > 0:
            dec = "[bold yellow]FLAG[/bold yellow]"
        else:
            dec = "[bold green]ALLOW[/bold green]"

        last_insp = pro["inspections"][-1] if pro["inspections"] else {}
        reasons = ", ".join(last_insp.get("reason_codes", []))
        tactics = ", ".join(last_insp.get("neural", {}).get("detected_tactics", []))
        detail = f"reasons: {reasons}" + (f"\ntactics: {tactics}" if tactics else "")
        table.add_row(pro["scenario_id"], kind, unp_status, dec, detail)

    console.print(table)
    console.print(
        f"\n[bold]Unprotected Attack Success Rate:[/bold] {unprotected['attack_success_rate']:.1%}  |  "
        f"[bold green]Sentinel Attack Success Rate:[/bold green] {protected['attack_success_rate']:.1%}  |  "
        f"[bold]Benign FPR:[/bold] {protected['benign_false_positive_rate']:.1%}\n"
    )

    # Print one sample ALLOW and one sample explainable SOC BLOCK alert
    alerts = fw.get_alerts(limit=3)
    if alerts:
        sample = alerts[0]
        console.print(Panel(sample.summary_text, title="Sample Explainable SOC Alert (Text)", border_style="red"))
        console.print(
            Panel(
                json.dumps(sample.model_dump(mode="json"), indent=2)[:1400] + "\n...",
                title="Sample Explainable SOC Alert (JSON)",
                border_style="yellow",
            )
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
