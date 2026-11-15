"""Two-panel numerical TPS/SPS information and frozen-prediction figure."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
holdout = json.loads((HERE / "holdout_results.json").read_text(encoding="utf-8"))
assert data["numerical_gate_pass"] and set(data["fits"]) == {"sps", "tps"}
assert holdout["numerical_gate_pass"] and not holdout["refit"]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .8, "svg.fonttype": "none", "pdf.fonttype": 42,
    "legend.frameon": False,
})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.23), constrained_layout=True)
colors = {"sps": "#677684", "tps": "#246e96"}
for mode in ("sps", "tps"):
    s = np.asarray(data["fits"][mode]["singular_values_A_per_pF"])
    axes[0].semilogy(np.arange(1, 7), s, "o-", ms=4, lw=1.5,
                     color=colors[mode], label=mode.upper())
axes[0].set(xlabel="Singular-value index", ylabel="A per pF",
            title="a  Conditional information, h1–20", xticks=np.arange(1, 7))
axes[0].grid(axis="y", alpha=.2)
axes[0].legend(loc="lower left")

order = [("TPS→SPS", data["fits"]["tps"]["frozen_h1_20"]),
         ("SPS→TPS", data["fits"]["sps"]["frozen_h1_20"]),
         ("TPS→bus +10%", holdout["frozen_score_h1_20"])]
x = np.arange(3)
width = .33
for side, offset, shade in (("primary_CM", -width/2, "#246e96"),
                            ("secondary_CM", width/2, "#72a8bc")):
    values = [100*item[side]["relative_error"] for _, item in order]
    bars = axes[1].bar(x+offset, values, width, color=shade,
                       label=side.replace("_", " "))
    for bar, v in zip(bars, values):
        axes[1].annotate(f"{v:.1f}%",
                         (bar.get_x()+bar.get_width()/2, v),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=5.5)
axes[1].set(yscale="log", ylim=(3, 350), ylabel="Complex-spectral L2 error",
            title="b  Frozen CM prediction",
            xticks=x, xticklabels=[q[0] for q in order])
axes[1].grid(axis="y", alpha=.2)
axes[1].legend(loc="upper left", ncols=2, fontsize=6)
fig.supxlabel("One 80 µs numerical run per modulation; no hardware uncertainty interval", fontsize=6)
fig.savefig(HERE / "tps_sps_result.svg", bbox_inches="tight")
fig.savefig(HERE / "tps_sps_result.pdf", bbox_inches="tight")
fig.savefig(HERE / "tps_sps_result.png", dpi=600, bbox_inches="tight")
plt.close(fig)
