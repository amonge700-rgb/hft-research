"""LAB56 reproducible quantitative figures; source data are LAB56 JSON/CSV."""
from __future__ import annotations

import csv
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

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.linewidth": .8, "legend.frameon": False})

data = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
with (HERE/"stress_runs.csv").open(encoding="utf-8", newline="") as handle:
    stress = list(csv.DictReader(handle))
with (HERE/"per_harmonic.csv").open(encoding="utf-8", newline="") as handle:
    harmonic = list(csv.DictReader(handle))

COLORS = {"LS": "#777777", "REG_PSD": "#adabb4", "Huber": "#be6d32",
          "FWLS": "#27658c", "Huber_PSD": "#895666"}
METHODS = ["LS", "REG_PSD", "Huber", "FWLS", "Huber_PSD"]
LABELS = {"LS": "LS", "REG_PSD": "REG-PSD", "Huber": "Huber",
          "FWLS": "FWLS", "Huber_PSD": "Huber-PSD"}


def export(fig, stem):
    fig.savefig(HERE/f"{stem}.svg", bbox_inches="tight")
    fig.savefig(HERE/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(HERE/f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(HERE/f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.1), gridspec_kw={"hspace": .55, "wspace": .42})
ax = axs[0, 0]
w = np.array(data["diagnostics"]["huber_group_weights"])
mean = w.mean(axis=1)
assert np.allclose(mean, data["diagnostics"]["frequency_weights"])
h = np.arange(1, 21)
ax.fill_between(h, w.min(axis=1), w.max(axis=1), color="#d7e6ef", alpha=.9,
                label="Huber terminal range")
ax.plot(h, mean, color=COLORS["FWLS"], marker="o", markersize=2.4, lw=1.2,
        label="FWLS frequency weight = Huber mean")
ax.set(xlim=(1, 20), ylim=(0, 1.03), xlabel="Harmonic index (0.1 MHz × h)", ylabel="Fit weight")
ax.set_title("a  Actual H0 downweighting", loc="left", fontweight="bold")
ax.legend(loc="upper left", fontsize=6)
ax.grid(axis="y", alpha=.2)


def band_panel(ax, band, title, xlim):
    y = np.arange(len(METHODS))
    for case, offset, marker in [("H2", -.11, "o"), ("H3", .11, "s")]:
        values = [data["scores"][case][band][name]["four_terminal"]["relative_error_pct"] for name in METHODS]
        ax.scatter(values, y+offset, c=[COLORS[name] for name in METHODS],
                   marker=marker, s=28, edgecolor="#333333", linewidth=.35)
    ax.set(yticks=y, yticklabels=[LABELS[name] for name in METHODS], xlim=xlim,
           xlabel="Four-terminal complex error (%)")
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.2)


band_panel(axs[0, 1], "h11_20", "b  Frozen h11–20 prediction", (1.3, 2.25))
band_panel(axs[1, 0], "h1_20", "c  Frozen h1–20 prediction", (.35, .47))

ax = axs[1, 1]
stress_methods = ["LS", "Huber", "FWLS", "Huber_PSD"]
for scenario, offset, marker, face in [("current_noise", -.09, "o", "full"),
                                       ("isolated_anomalies", .09, "s", "none")]:
    for i, name in enumerate(stress_methods):
        vals = np.array([float(row["capacitance_vector_drift_pct"]) for row in stress
                         if row["scenario"] == scenario and row["method"] == name])
        assert len(vals) == 20
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.errorbar(i+offset, med, yerr=[[med-q25], [q75-med]], fmt=marker,
                    color=COLORS[name], markerfacecolor=COLORS[name] if face == "full" else "white",
                    markeredgecolor=COLORS[name], markersize=4, capsize=2, lw=.8)
ax.set(xticks=np.arange(4), xticklabels=[LABELS[name] for name in stress_methods],
       yscale="log", ylabel="Capacitance-vector drift (%)")
ax.tick_params(axis="x", labelrotation=25)
ax.set_title("d  Perturbation sensitivity", loc="left", fontweight="bold")
ax.text(.02, .98, "● noise   □ anomaly; median [Q1,Q3], 20 seeds",
        ha="left", va="top", transform=ax.transAxes, fontsize=6)
ax.grid(axis="y", alpha=.2)
fig.subplots_adjust(left=.12, right=.98, top=.92, bottom=.11, hspace=.55, wspace=.42)
fig.text(.55, .515, "● H2    ■ H3", ha="center", fontsize=7)
export(fig, "mechanism_comparison")


fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"wspace": .25})
for ax, case in zip(axs, ("H2", "H3")):
    ax.axvspan(10.5, 20.5, color="#f5f6f7", zorder=0)
    for name, marker in (("LS", "o"), ("Huber", "s"), ("FWLS", "^")):
        rows = [row for row in harmonic if row["case"] == case and row["model"] == name]
        assert len(rows) == 20
        ax.plot([int(row["harmonic"]) for row in rows],
                [float(row["complex_error_norm_mA"]) for row in rows],
                color=COLORS[name], marker=marker, markersize=2.4, lw=1.05, label=LABELS[name])
    ax.set(xlim=(1, 20), xlabel="Harmonic index (0.1 MHz × h)")
    ax.set_title(f"{case}: absolute four-terminal error", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.2)
axs[0].set_ylabel("Complex error norm (mA)")
axs[1].legend(loc="upper right", ncol=3, fontsize=6)
fig.subplots_adjust(left=.09, right=.98, top=.87, bottom=.19, wspace=.25)
export(fig, "per_harmonic_error")
