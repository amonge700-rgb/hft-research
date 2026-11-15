"""Truth-isolated scorer and plotter for LAB41 Gate B robustness."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LAB = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[6]
TRUTH_PATH = WORKSPACE / "wf1_classic_3c_closedloop_20261022" / "truth.json"
CAP_NAMES = ("Cp", "Cs", "Cps")


def main() -> None:
    truth_json = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    truth = np.array([truth_json[f"{name}_pF"] for name in CAP_NAMES])
    rows = []
    with (LAB / "ROBUSTNESS_ESTIMATES.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            estimate = np.array([float(row[name]) for name in CAP_NAMES])
            error = (estimate - truth) / truth * 100.0
            scored = dict(row)
            for name, value in zip(CAP_NAMES, error):
                scored[f"{name}_signed_error_percent"] = float(value)
                scored[f"{name}_absolute_error_percent"] = float(abs(value))
            scored["max_absolute_error_percent"] = float(np.max(np.abs(error)))
            rows.append(scored)
    with (LAB / "ROBUSTNESS_RESULTS.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["condition_family"]][row["method"]].append(row)
    summary = {}
    for family, methods in grouped.items():
        summary[family] = {}
        for method, items in methods.items():
            nonnominal = [item for item in items if item["condition_value"] not in ("0.0", "inf")]
            target = nonnominal or items
            summary[family][method] = {
                "worst_max_parameter_error_percent": max(float(item["max_absolute_error_percent"]) for item in target),
                "worst_holdout_total_current_relative_error": max(float(item["holdout_total_current_relative_error"]) for item in target),
                "worst_holdout_cap_increment_relative_error": max(float(item["holdout_cap_increment_relative_error"]) for item in target),
            }
    (LAB / "ROBUSTNESS_SUMMARY.json").write_text(json.dumps({
        "truth_path": str(TRUTH_PATH),
        "truth_pF": dict(zip(CAP_NAMES, truth.tolist())),
        "summary_excluding_nominal_where_applicable": summary,
    }, indent=2), encoding="utf-8")

    families = ["leakage_L_error", "leakage_R_error", "current_delay", "current_bandwidth"]
    methods = ["M1_full_cycle", "M5_E4_fixed160", "M5_E5_fixed160"]
    colors = ["#202020", "#2878b5", "#e68a00"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    for ax, family in zip(axes.flat, families):
        for method, color in zip(methods, colors):
            items = grouped[family][method]
            x = np.arange(len(items))
            y = [float(item["max_absolute_error_percent"]) for item in items]
            ax.plot(x, y, "o-", label=method, color=color, linewidth=1.4, markersize=4)
        labels = [item["condition_value"] for item in grouped[family][methods[0]]]
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_yscale("log")
        ax.set_title(family)
        ax.set_ylabel("max |parameter error| (%)")
        ax.grid(alpha=0.25, which="both")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(LAB / "figures" / "gate_b_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
