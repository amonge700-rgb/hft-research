"""Publication-style summary of EXP-041 test rows only."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ROWS = list(csv.DictReader((ROOT / "results" / "trials.csv").open(encoding="utf-8")))
TEST = [r for r in ROWS if r["split"] == "test"]
assert len(TEST) == 64

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.linewidth": .8, "legend.frameon": False})
colors = {"physics": "#406c85", "hybrid": "#d38758"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")

for k, skew in enumerate(["20/30", "0/0"]):
    rr = [r for r in TEST if r["skew_ns"] == skew]
    e = {m: 100 * np.array([abs(float(r[f"cx_{m}_pF"]) - float(r["cx_true_pF"])) /
                            float(r["cx_true_pF"]) for r in rr]) for m in colors}
    for a, b in zip(e["physics"], e["hybrid"]):
        ax1.plot([k * 3, k * 3 + 1], [a, b], color="#bdc4c8", lw=.45, zorder=1)
    for j, m in enumerate(colors):
        x = k * 3 + j
        ax1.scatter(np.full(len(rr), x), e[m], s=9, facecolor=colors[m],
                    edgecolor="white", linewidth=.2, alpha=.8, zorder=2)
        ax2.bar(x, np.quantile(e[m], .95), width=.7, color=colors[m],
                label=m if k == 0 else None)

for ax in (ax1, ax2):
    ax.axhline(5, color="#555555", ls="--", lw=.7)
    ax.set_xticks([.5, 3.5], ["20/30 ns skew", "0/0 ns skew"])
    ax.set_ylabel("Absolute Cx error (%)")
ax1.set_title("a  Held-out geometry trials (n=32/group)", loc="left", weight="bold")
ax2.set_title("b  95th-percentile error", loc="left", weight="bold")
ax2.legend(loc="upper right", ncol=2)
ax1.set_ylim(bottom=0)
ax2.set_ylim(0, 6)
fig.savefig(ROOT / "results" / "figure1.svg", bbox_inches="tight")
fig.savefig(ROOT / "results" / "figure1.pdf", bbox_inches="tight")
fig.savefig(ROOT / "results" / "figure1.png", dpi=300, bbox_inches="tight")
plt.close(fig)
