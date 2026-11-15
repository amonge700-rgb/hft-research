"""All held-out paired errors and predeclared P95 comparisons for EXP-043."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
with (OUT / "trials.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
assert len(rows) == 192

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .8, "legend.frameon": False,
})

scenarios = ["matched", "redistribution", "sensor_35MHz_1ns"]
labels = ["Matched", "Branch distribution", "Sensor response"]
colors = ["#355C7D", "#C27B4E", "#8073A8"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1, 1.23]})

for scenario, label, color in zip(scenarios, labels, colors):
    rr = [r for r in rows if r["scenario"] == scenario]
    true = np.array([float(r["cx_true_pF"]) for r in rr])
    physics = np.array([float(r["cx_physics_pF"]) for r in rr])
    direct = np.array([float(r["cx_direct_pF"]) for r in rr])
    ax.scatter(100 * abs(physics - true) / true, 100 * abs(direct - true) / true,
               s=12, alpha=.56, color=color, label=f"{label} (n={len(rr)})", linewidths=0)
ax.plot([0, 40], [0, 40], color="black", lw=.7, ls="--")
ax.set(xlim=(0, 40), ylim=(0, 40), xlabel="Physical estimator error (%)",
       ylabel="Direct network error (%)")
ax.text(.02, .98, "a  Paired test cases", transform=ax.transAxes, va="top", fontweight="bold")
ax.legend(loc="lower right", fontsize=6.1, handletextpad=.3)

metrics = {(r["scenario"], r["skew_ns"], r["method"]): 100 * r["p95"] for r in summary["metrics"]}
positions = np.arange(6)
for i, scenario in enumerate(scenarios):
    for j, skew in enumerate(["20/30", "0/0"]):
        pos = 2 * i + j
        bx.bar(pos - .18, metrics[(scenario, skew, "physics")], width=.34,
               color="#707070", label="Physical" if pos == 0 else None)
        bx.bar(pos + .18, metrics[(scenario, skew, "direct")], width=.34,
               color=colors[i], label="Direct network" if pos == 0 else None)
bx.axhline(5, color="#9B413D", lw=.8, ls=":")
bx.text(5.48, 5.5, "5% matched-case target", color="#9B413D", ha="right", fontsize=6)
bx.set_xticks(positions, ["20/30", "0/0"] * 3)
bx.set_ylabel("P95 relative Cx error (%)")
bx.set_ylim(0, 31)
bx.text(.02, .98, "b  P95 by condition (n=32 each)", transform=bx.transAxes,
        va="top", fontweight="bold")
bx.text(1, -0.18, "Matched", transform=bx.get_xaxis_transform(), ha="center")
bx.text(3, -0.18, "Branch distribution", transform=bx.get_xaxis_transform(), ha="center")
bx.text(5, -0.18, "Sensor response", transform=bx.get_xaxis_transform(), ha="center")
bx.legend(loc="upper right", fontsize=6.1)
fig.subplots_adjust(left=.09, right=.985, top=.93, bottom=.25, wspace=.32)
fig.savefig(OUT / "figure1.svg", bbox_inches="tight")
fig.savefig(OUT / "figure1.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure1.png", dpi=300, bbox_inches="tight")
plt.close(fig)
