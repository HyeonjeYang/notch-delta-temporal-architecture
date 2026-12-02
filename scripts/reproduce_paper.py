"""Run the analyses behind the paper's results and figures, in dependency order.

    python scripts/reproduce_paper.py            # all analyses, then Figs 1-4 and S1 Fig (long)
    python scripts/reproduce_paper.py --reuse    # reuse checksum-verified nonlinear trajectories
    python scripts/reproduce_paper.py --figures  # only redraw the figures from existing data
    python scripts/reproduce_paper.py --list     # print the steps without running them

Data are written to figures/data/ and output/paper_2026_11/; figures to
output/paper_2026_11/figures/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ANALYSIS = [
    # Linear analysis, the 4,000-point reference design and static-gain audits
    "linear_analysis", "verify_critical_point", "global_sample", "audit_revision",
    "audit_signed_mode_gain", "timescale_family", "growth_validation",
    # Replicate designs and fixed-mean pathway resolution
    "robustness_study", "validate_robustness_cases", "write_robustness_report", "pathway_resolution",
    # Initial states and time-step audit
    "initial_condition_robustness", "timestep_audit",
    # Nonlinear lattice comparisons (cluster_selection supplies the reference trajectories)
    "cluster_selection", "espl_comparison", "espl_followup", "espl_robustness", "espl_realisation_check",
    "espl_turnover_audit", "espl_turnover_linear_check", "joint_turnover_robustness",
    "joint_turnover_critical_check", "selection_statistics", "audit_molecular_patterns",
    # Independent numerical audits
    "audit_paper_package", "audit_nonlinear_filtering",
]
FIGURES = ["prepare_circuit_schematic", "prepare_paper_figures"]
REUSABLE = {"cluster_selection", "espl_comparison", "espl_followup", "espl_robustness", "espl_realisation_check",
            "espl_turnover_audit", "joint_turnover_robustness", "joint_turnover_critical_check"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", action="store_true", help="only redraw the figures from existing data")
    parser.add_argument("--reuse", action="store_true", help="reuse checksum-verified nonlinear trajectory cases")
    parser.add_argument("--list", action="store_true", help="print the steps and exit")
    args = parser.parse_args()
    steps = FIGURES if args.figures else ANALYSIS + FIGURES
    for step in steps:
        script = ROOT / "scripts" / f"{step}.py"
        if not script.exists():
            sys.exit(f"missing scripts/{step}.py")
        command = [sys.executable, str(script)] + (["--reuse"] if args.reuse and step in REUSABLE else [])
        print("python " + " ".join(["scripts/" + script.name] + command[2:]), flush=True)
        if not args.list:
            subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
