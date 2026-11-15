"""Generate the three audit figures required by LAB41."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LAB = Path(__file__).resolve().parents[1]
FIGURES = LAB / "figures"


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    estimates = json.loads((LAB / "ESTIMATES.json").read_text(encoding="utf-8"))
    scored = json.loads((LAB / "SCORED_RESULTS.json").read_text(encoding="utf-8"))

    groups = list(estimates["multi_event"])
    ranks = [estimates["multi_event"][g]["fixed_160_samples"]["effective_rank_rtol_1e-3"] for g in groups]
    event_counts = [len(estimates["multi_event"][g]["fixed_160_samples"]["event_types"]) for g in groups]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(range(len(groups)), ranks, "o-", color="#1167b1")
    for i, count in enumerate(event_counts):
        ax.annotate(f"{count} event(s)", (i, ranks[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups)), [g.split("_", 1)[0] for g in groups])
    ax.set_ylim(0, 3.35)
    ax.set_ylabel("Effective rank (relative threshold 1e-3)")
    ax.set_xlabel("Event combination, fixed 160 time samples")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "event_count_vs_effective_rank.png")

    min_singular = [estimates["multi_event"][g]["fixed_160_samples"]["normalized_singular"][-1] for g in groups]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(range(len(groups)), min_singular, color="#e68a00")
    ax.axhline(1e-3 * max(max(estimates["multi_event"][g]["fixed_160_samples"]["normalized_singular"]) for g in groups),
               color="black", linestyle="--", linewidth=1, label="1e-3 relative reference")
    ax.set_xticks(range(len(groups)), [g.split("_", 1)[0] for g in groups])
    ax.set_yscale("log")
    ax.set_ylabel("Smallest column-normalized singular value")
    ax.set_xlabel("Event combination, fixed 160 time samples")
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(frameon=False)
    save(fig, "event_type_vs_min_singular.png")

    selected = [f"multi/{g}/fixed_160_samples" for g in groups] + ["baseline/M1_full_cycle"]
    values = []
    labels = []
    for method in selected:
        if method in scored["noiseless"]:
            values.append([scored["noiseless"][method]["absolute_error_percent"][n] for n in ("Cp", "Cs", "Cps")])
            labels.append(method.split("/")[1].split("_")[0])
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = np.arange(len(labels))
    width = 0.25
    for offset, name, color in zip((-1, 0, 1), ("Cp", "Cs", "Cps"), ("#2878b5", "#9ac9db", "#f8ac8c")):
        ax.bar(x + offset * width, [row[offset + 1] for row in values], width, label=name, color=color)
    ax.set_xticks(x, labels)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_ylabel("Noiseless absolute parameter error (%)")
    ax.set_xlabel("Method / event combination")
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(frameon=False)
    save(fig, "parameter_error_by_event_combination.png")

    by_method: dict[str, list[float]] = defaultdict(list)
    with (LAB / "TRIAL_ESTIMATES.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["family"] == "multi" and row["method"].endswith("fixed_160_samples"):
                by_method[row["method"].split("/", 1)[0]].append(float(row["Cps"]))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    keys = list(by_method)
    ax.boxplot([by_method[k] for k in keys], tick_labels=[k.split("_", 1)[0] for k in keys], showfliers=False)
    ax.axhline(scored["truth_pF"]["Cps"], color="black", linestyle="--", linewidth=1, label="truth")
    ax.set_ylabel("Cps estimate (pF), 0.25 mA noise")
    ax.set_xlabel("Event combination, fixed 160 time samples")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save(fig, "noise_cps_by_event_combination.png")


if __name__ == "__main__":
    main()
