"""Submission-sized figure for the predeclared LAB37 two-current stress test."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25), constrained_layout=True)
blue = "#24588A"
orange = "#BB5A32"
gray = "#67717D"

# A. Structural information: no current values are synthesized in the fit.
indices = np.arange(1, 7)
ax[0].semilogy(indices, data["two_current_singular_values"], "o-", color=orange,
               linewidth=1.5, markersize=4, label="2 measured currents")
ax[0].semilogy(indices, data["unmeasured_four_current_singular_values"], "s--",
               color=blue, linewidth=1.4, markersize=3.6,
               label="4-current design (not measured)")
ax[0].set(xlabel="Singular-value index", ylabel="Column-normalized singular value",
          xticks=indices, ylim=(1e-17, 5), title="(a) Observable directions")
ax[0].grid(axis="y", alpha=.2)
ax[0].legend(loc="lower left", frameon=False, handlelength=1.8)

# B. Score actual energy coordinates, not merely the waveform residual.
names = [r"$C_x$", r"$C_{d1}$", r"$C_{d2}$"]
param = np.array([100 * data["relative_parameter_error"][k]
                  for k in ["Cx", "Cd1", "Cd2"]])
ax[1].bar(np.arange(3), param, color=[blue, orange, blue], width=.62)
ax[1].axhline(10, color=gray, linestyle="--", linewidth=1)
for x, y in enumerate(param):
    ax[1].text(x, y + 1.0, f"{y:.1f}", ha="center", va="bottom", fontsize=7)
ax[1].set(xticks=np.arange(3), xticklabels=names, ylim=(0, 67),
          ylabel="Absolute reference error (%)", title="(b) Parameter recovery")

# C. Held-out harmonics from the same cycle: 2.1--4 MHz.
order = ["full_56turn_BE", "projected_reference", "fitted_six_coefficients"]
labels = ["Full 56-turn\nBE replay", "Projected\nreference", "Fitted\n6 coefficients"]
held = [100 * data["scores"][k]["holdout_h21_40"]["increment_relative_error"]
        for k in order]
ax[2].bar(np.arange(3), held, color=[gray, blue, orange], width=.63)
ax[2].axhline(10, color=gray, linestyle="--", linewidth=1)
for x, y in enumerate(held):
    ax[2].text(x, y + .8, f"{y:.1f}", ha="center", va="bottom", fontsize=7)
ax[2].set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 33),
          ylabel="Capacitive-increment error (%)",
          title="(c) Held-out h = 21--40")

fig.savefig(HERE / "cm_dm_56turn_validation.pdf", bbox_inches="tight", facecolor="white")
fig.savefig(HERE / "cm_dm_56turn_validation.svg", bbox_inches="tight", facecolor="white")
fig.savefig(HERE / "cm_dm_56turn_validation.png", dpi=600,
            bbox_inches="tight", facecolor="white")
fig.savefig(HERE / "cm_dm_56turn_validation.tiff", dpi=600,
            bbox_inches="tight", facecolor="white")
plt.close(fig)
