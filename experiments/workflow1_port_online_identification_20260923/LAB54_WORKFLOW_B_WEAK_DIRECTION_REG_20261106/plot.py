"""Traceable LAB54 comparison figure from results.json only (Python backend)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPS = HERE.parent/"LAB53_WORKFLOW_B_GAMMA_M_20261106/.deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

data = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
lam = np.array(data["lambda_grid"])
cv = np.array([100*np.sqrt(data["cv_mean_squared_relative_error"][str(x)]) for x in lam])
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.35]})

# a: all predeclared lambda values; categorical x retains lambda=0 explicitly.
ax = axs[0]
xx = np.arange(len(lam))
ax.plot(xx, cv, color="#326792", marker="o", ms=3.4, lw=1.2)
sel = int(np.where(lam == data["selected_lambda"])[0][0])
ax.scatter([sel], [cv[sel]], s=34, facecolor="#d18b32", edgecolor="black", linewidth=0.5, zorder=4)
ax.set_xticks(xx, ["0", "1e-4", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2", "0.1", "0.3", "1"], rotation=45)
ax.set_ylabel("H0 block-CV error (%)")
ax.set_xlabel("Weak-direction penalty $\\lambda$")
ax.set_title("a  H0-only tuning", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.2)

# b: percentage-point change relative to the same LAB53 PSD baseline.
ax = axs[1]
channels = ["four_terminal", "primary_CM", "secondary_CM", "primary_DM", "secondary_DM"]
labels = ["4 terminals", "Primary CM", "Secondary CM", "Primary DM", "Secondary DM"]
yy = np.arange(len(channels))
for case, offset, color, marker in [("H2", -0.11, "#326792", "o"), ("H3", 0.11, "#d18b32", "s")]:
    delta = [data["scores"][case]["LAB54_selected_reg_PSD"][ch]["relative_error_pct"] -
             data["scores"][case]["LAB53_joint_PSD"][ch]["relative_error_pct"] for ch in channels]
    ax.scatter(delta, yy+offset, s=20, label=case, color=color, marker=marker, zorder=3)
ax.axvline(0, color="#444444", lw=0.8)
ax.set_yticks(yy, labels)
ax.invert_yaxis()
ax.set_xlabel("Error change vs. unregularized PSD (percentage points)")
ax.set_title("b  Frozen operating-point prediction", loc="left", fontweight="bold")
ax.text(0.04, 0.94, "H2  ●      H3  ■", transform=ax.transAxes, va="top", fontsize=7)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout(w_pad=2.4)
fig.savefig(HERE/"comparison.svg", bbox_inches="tight")
fig.savefig(HERE/"comparison.pdf", bbox_inches="tight")
fig.savefig(HERE/"comparison.tiff", dpi=600, bbox_inches="tight")
fig.savefig(HERE/"comparison.png", dpi=600, bbox_inches="tight")
plt.close(fig)
