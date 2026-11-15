"""EXP-038 quantitative grid; all points come from saved result files."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": .8, "legend.frameon": False,
})

with (OUT / "cap_spectrum.json").open(encoding="utf-8") as f:
    cap = json.load(f)
with (OUT / "joint_spectrum.json").open(encoding="utf-8") as f:
    joint = json.load(f)
with (OUT / "fit_summary.json").open(encoding="utf-8") as f:
    fits = json.load(f)["summary"]

labels = [f"{r['skew_primary_ns']}/{r['skew_secondary_ns']}" for r in cap]
xx = np.arange(len(labels))
assert all(min(r["singular_values"]) > 0 for r in cap)
assert all(min(r["conditional_cap_singular_values"]) > 0 and
           min(r["data_singular_values"]) > 0 and
           min(r["prior_singular_values"]) > 0 for r in joint)
assert all(min(r["error_p95_pct"].values()) > 0 for r in fits)
colors = ["#33465e", "#436a89", "#59889b", "#7a9e9b", "#b3945e", "#bb5d4c"]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.5), constrained_layout=True)

ax = axs[0, 0]
for k in range(6):
    ax.plot(xx, [r["singular_values"][k] for r in cap], marker="o", lw=1.2,
            ms=3.5, color=colors[k], label=f"$\\sigma_{{{k+1}}}$")
ax.set_yscale("log")
ax.set_ylabel("Whitened capacitance singular value")
ax.set_title("a  Six-coordinate fixed-background spectrum", loc="left", fontweight="bold")
ax.legend(ncol=3, fontsize=6, loc="lower right")

ax = axs[0, 1]
vals = np.array([[r["conditional_cap_singular_values"][-1]
                  for r in joint if r["skew_primary_ns"] == c["skew_primary_ns"]
                  and r["skew_secondary_ns"] == c["skew_secondary_ns"]] for c in cap])
ax.plot(xx, np.median(vals, axis=1), color="#bb5d4c", marker="o", label="Median")
ax.fill_between(xx, vals.min(axis=1), vals.max(axis=1), color="#bb5d4c", alpha=.18,
                label="12-device range")
ax.set_yscale("log")
ax.set_ylabel("Conditional $\\sigma_6$ after 13 nuisances")
ax.set_title("b  Conditional information", loc="left", fontweight="bold")
ax.legend(fontsize=6)

ax = axs[1, 0]
for key, color, name in [("Cx_error_pct", "#33465e", "$C_x$"),
                         ("Cd1_error_pct", "#bb5d4c", "$C_{d1}$"),
                         ("Cd2_error_pct", "#59889b", "$C_{d2}$")]:
    ax.plot(xx, [r["error_p95_pct"][key] for r in fits], marker="o", lw=1.2,
            ms=3.5, color=color, label=name)
ax.axhline(10, color="0.4", lw=.8, ls="--", label="10% target")
ax.set_yscale("log")
ax.set_ylabel("Absolute relative error, $P_{95}$ (%)")
ax.set_title("c  Noisy joint fits; 240 trials per condition", loc="left", fontweight="bold")
ax.legend(fontsize=6, ncol=2, loc="upper right")

ax = axs[1, 1]
data = []
prior = []
for c in cap:
    rr = [r for r in joint if r["skew_primary_ns"] == c["skew_primary_ns"]
          and r["skew_secondary_ns"] == c["skew_secondary_ns"]]
    data.append(np.median([r["data_singular_values"][-1] for r in rr]))
    prior.append(np.median([r["prior_singular_values"][-1] for r in rr]))
ax.plot(xx, data, color="#33465e", marker="o", label="Data only")
ax.plot(xx, prior, color="#b3945e", marker="s", label="With 0.1% gain prior")
ax.set_yscale("log")
ax.set_ylabel("Smallest singular value, 19 coordinates")
ax.set_title("d  Gain-calibration dependence", loc="left", fontweight="bold")
ax.legend(fontsize=6)

for ax in axs.ravel():
    ax.set_xticks(xx, labels)
    ax.set_xlabel("Primary/secondary leg skew (ns)")
    ax.grid(axis="y", color=".9", lw=.5)

stem = FIG / "skew_information_and_fit"
fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
plt.close(fig)
