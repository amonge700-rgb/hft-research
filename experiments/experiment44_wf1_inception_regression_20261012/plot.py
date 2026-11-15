"""Development curves and all predeclared P95 conditions for EXP-044."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
with (OUT / "history.csv").open(encoding="utf-8") as f:
    history = list(csv.DictReader(f))
summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
assert len(summary["metrics"]) == 18

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .8, "legend.frameon": False,
})

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1, 1.45]})
epochs = np.array([int(r["epoch"]) for r in history])
train = np.array([float(r["train_mse"]) for r in history])
validation = np.array([float(r["validation_mse"]) for r in history])
ax.plot(epochs, train, color="#527597", lw=1.1, label="Training")
ax.plot(epochs, validation, color="#B26E55", lw=1.1, label="Validation")
best = summary["training"]["best_epoch"]
ax.axvline(best, color="#555555", ls="--", lw=.8)
ax.text(best + 3, .035, f"selected epoch {best}", rotation=90, va="top", fontsize=6)
ax.set(xlabel="Epoch", ylabel="Mean squared log-ratio error", yscale="log", ylim=(1e-4, 1e-1))
ax.text(.02, .98, "a  Training and validation", transform=ax.transAxes, va="top", fontweight="bold")
ax.legend(loc="upper right", fontsize=6.2)

scenarios = ["matched", "redistribution", "sensor_35MHz_1ns"]
methods = ["physics", "small_cnn", "inception"]
colors = {"physics": "#747474", "small_cnn": "#527597", "inception": "#B26E55"}
names = {"physics": "Physical", "small_cnn": "Small CNN", "inception": "Inception-style"}
metric = {(r["scenario"], r["skew_ns"], r["method"]): r for r in summary["metrics"]}
positions = np.arange(6)
for offset, method in zip([-.19, 0, .19], methods):
    values = [100 * metric[(scenario, skew, method)]["p95"]
              for scenario in scenarios for skew in ["20/30", "0/0"]]
    bx.scatter(positions + offset, values, s=30, marker="o", color=colors[method],
               label=names[method], zorder=3)
bx.axhline(5, color="#9B413D", lw=.8, ls=":")
bx.text(5.45, 5.5, "5% target", color="#9B413D", ha="right", fontsize=6)
bx.set_yscale("log")
bx.set_ylim(1.5, 100)
bx.set_yticks([2, 5, 10, 30, 60], ["2", "5", "10", "30", "60"])
bx.set_xticks(positions, ["20/30", "0/0"] * 3)
bx.set_ylabel("P95 relative Cx error (%) · log scale")
bx.text(.02, .98, "b  Development diagnostic (n=32 per group)",
        transform=bx.transAxes, va="top", fontweight="bold")
for x, name in [(1, "Matched"), (3, "Branch distribution"), (5, "Sensor response")]:
    bx.text(x, -.17, name, transform=bx.get_xaxis_transform(), ha="center", fontsize=6.5)
bx.legend(loc="lower center", bbox_to_anchor=(.5, 1.05), fontsize=6.2, ncol=3,
          handletextpad=.3, columnspacing=.8)
fig.text(.5, .025, "Previously viewed test geometries; same synthetic COMSOL-matrix teacher",
         ha="center", fontsize=6, color="#555555")
fig.subplots_adjust(left=.09, right=.99, top=.83, bottom=.28, wspace=.35)
fig.savefig(OUT / "figure1.svg", bbox_inches="tight")
fig.savefig(OUT / "figure1.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure1.png", dpi=300, bbox_inches="tight")
plt.close(fig)
