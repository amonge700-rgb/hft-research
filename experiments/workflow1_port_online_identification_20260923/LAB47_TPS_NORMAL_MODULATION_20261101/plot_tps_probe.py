"""Diagnostic comparison of archived SPS and one exploratory TPS simulation."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SPS = HERE.parent / "LAB43_CM_POWER_CONDITION_20261028" / "closedloop_80us_5ns_four_current_power2.csv"
TPS = HERE / "tps_probe_80us.csv"
R = json.loads((HERE / "tps_probe_results.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": .8, "svg.fonttype": "none", "pdf.fonttype": 42,
    "legend.frameon": False,
})


def modes(path):
    x = np.loadtxt(path, delimiter=",")
    assert x.shape == (16001, 9) and np.all(np.isfinite(x))
    x = x[-2001:-1]
    v = x[:, 1:5]
    return x[:, 0] * 1e6, np.column_stack((
        v[:, 0] - v[:, 1], v[:, 2] - v[:, 3],
        (v[:, 0] + v[:, 1] - v[:, 2] - v[:, 3]) / 2,
    ))


ts, ms = modes(SPS)
tt, mt = modes(TPS)
fig, ax = plt.subplots(2, 2, figsize=(7.205, 4.252), constrained_layout=True)
colors = {"SPS": "#555b62", "TPS": "#246b9a"}
for axis, col, label, panel in zip(ax.flat[:3], range(3),
                                    (r"$d_p$ (V)", r"$d_s$ (V)", r"$c$ (V)"),
                                    "abc"):
    axis.plot(ts, ms[:, col], color=colors["SPS"], lw=.9, label="SPS")
    axis.plot(tt, mt[:, col], color=colors["TPS"], lw=.9, label="TPS trial", alpha=.88)
    axis.set(xlim=(70, 80), ylabel=label, xlabel="Time (µs)")
    axis.text(.015, .97, panel, transform=axis.transAxes, va="top", fontweight="bold", fontsize=8)
    axis.grid(alpha=.16, linewidth=.5)
ax[0, 0].legend(loc="lower right", ncol=2)

axis = ax[1, 1]
for name, tag in (("SPS", "sps"), ("TPS trial", "tps")):
    item = R[tag]
    assert np.all(np.asarray(item["singular_values_A_per_pF"]) > 0)
    axis.plot(range(1, 7), item["singular_values_A_per_pF"], "o-", lw=1.1,
              ms=3.5, color=colors["SPS" if tag == "sps" else "TPS"], label=name)
axis.set(xlabel="Singular-value index", ylabel="Sensitivity (A/pF)",
         xticks=range(1, 7), yscale="log")
axis.text(.015, .97, "d", transform=axis.transAxes, va="top", fontweight="bold", fontsize=8)
axis.grid(alpha=.16, linewidth=.5, which="both")
axis.legend(loc="lower left")
fig.suptitle("Exploratory bridge-inner shift: SPS 91.7 W, TPS 73.3 W; no explicit dead time", fontsize=8)
fig.savefig(HERE / "tps_probe_diagnostic.svg", bbox_inches="tight")
fig.savefig(HERE / "tps_probe_diagnostic.pdf", bbox_inches="tight")
fig.savefig(HERE / "tps_probe_diagnostic.png", dpi=300, bbox_inches="tight")
fig.savefig(HERE / "tps_probe_diagnostic.tiff", dpi=600, bbox_inches="tight")
plt.close(fig)
