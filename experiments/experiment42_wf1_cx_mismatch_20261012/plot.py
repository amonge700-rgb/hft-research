"""EXP-042 Cx stress-test figure; all test cases are represented."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))["metrics"]
assert len(METRICS) == 12
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.linewidth": .8, "legend.frameon": False})

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained")
scenarios = ["matched", "redistribution", "sensor_35MHz_1ns"]
labels = ["Matched", "Branch\nredistribution", "Sensor\n35 MHz + 1 ns"]
colors = {"physics": "#406c85", "hybrid": "#d38758"}
for ax, skew, panel in zip(axs, ["20/30", "0/0"], ["a", "b"]):
    for j, method in enumerate(["physics", "hybrid"]):
        yy = [100 * next(m["p95"] for m in METRICS if m["scenario"] == scenario and
                         m["skew_ns"] == skew and m["method"] == method) for scenario in scenarios]
        xx = np.arange(3) + (j - .5) * .34
        bars = ax.bar(xx, yy, .32, color=colors[method], label=method if panel == "a" else None)
        for bar, scenario in zip(bars, scenarios):
            m = next(m for m in METRICS if m["scenario"] == scenario and m["skew_ns"] == skew and m["method"] == method)
            if m["false_accept"]:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .6,
                        f"{m['false_accept']}/32", ha="center", va="bottom", fontsize=6, color="#743924")
    ax.axhline(5, color="#555555", ls="--", lw=.8)
    ax.set_xticks(np.arange(3), labels)
    ax.set_title(f"{panel}  {skew} ns skew; n=32/scenario", loc="left", weight="bold")
    ax.set_ylabel("Cx absolute relative error, P95 (%)")
    ax.set_ylim(0, 33)
axs[0].legend(loc="upper left", ncol=2)
axs[1].text(.02, .96, "labels above bars: false accepts", transform=axs[1].transAxes,
            va="top", fontsize=6, color="#743924")
fig.savefig(ROOT / "results" / "figure1.svg", bbox_inches="tight")
fig.savefig(ROOT / "results" / "figure1.pdf", bbox_inches="tight")
fig.savefig(ROOT / "results" / "figure1.png", dpi=600, bbox_inches="tight")
plt.close(fig)
