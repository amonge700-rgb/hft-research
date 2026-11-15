"""Two traceable Python figures for archived h1-h20 CM/DM contribution data."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = list(csv.DictReader((HERE / "per_harmonic.csv").open(encoding="utf-8")))
RESULT = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["results"]
assert len(DATA) == 80 and all(sum(r["condition"] == c for r in DATA) == 20 for c in ("H0", "H1", "H2", "H3"))

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
                     "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
                     "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "savefig.facecolor": "white"})
COLORS = {"Mcc_cdot": "#353535", "Mpc_dpdot": "#3375A9", "Msc_dsdot": "#D98A41",
          "primary_CM_cap_sum": "#1B8F7A", "observed": "#161616", "six": "#3375A9",
          "off": "#D98A41", "three": "#858A93"}


def rows(condition):
    return [r for r in DATA if r["condition"] == condition]


def vals(records, field):
    return np.asarray([float(r[field]) for r in records])


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def components():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.65), sharex=True, sharey=True)
    labels = {"Mcc_cdot": r"$M_{cc}\dot c$", "Mpc_dpdot": r"$M_{pc}\dot d_p$",
              "Msc_dsdot": r"$M_{sc}\dot d_s$", "primary_CM_cap_sum": "vector sum"}
    for ax, condition in zip(axes.flat, ("H0", "H1", "H2", "H3")):
        rr = rows(condition)
        x = vals(rr, "frequency_Hz") / 1e6
        for term in ("primary_CM_cap_sum", "Mpc_dpdot", "Msc_dsdot", "Mcc_cdot"):
            y = vals(rr, term + "_mag_A") * 1e3
            ax.semilogy(x, np.maximum(y, 1e-8), color=COLORS[term],
                        linewidth=.8 if term == "primary_CM_cap_sum" else 1.0,
                        linestyle="--" if term == "primary_CM_cap_sum" else "-",
                        marker="o" if term == "primary_CM_cap_sum" else None,
                        markersize=2.8, label=labels[term])
        ratio = RESULT[condition]["cm_components"]["cancellation_ratio"]
        ax.set_title(f"{condition}    cancellation ratio = {ratio:.3f}", loc="left", fontsize=7)
        ax.grid(alpha=.2, linewidth=.4, which="both")
        ax.set_xlim(.05, 2.05)
        ax.set_ylim(1e-5, 1e1)
    for ax in axes[1]:
        ax.set_xlabel("frequency (MHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("primary CM capacitive component (mA)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.025), fontsize=6.5)
    fig.tight_layout(rect=[0, .04, 1, 1])
    save(fig, "figure_1_cm_components")


def reconstruction():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.41), sharex=True, sharey=True)
    methods = [("observed", "observed", "#161616", "o", "-"),
               ("six", "six frozen", "#3375A9", None, "-"),
               ("off", "Mpc,Msc=0 frozen", "#D98A41", None, "--"),
               ("three", "three refit H0", "#858A93", None, ":")]
    for row, condition in enumerate(("H2", "H3")):
        rr = rows(condition)
        x = vals(rr, "frequency_Hz") / 1e6
        for col, side in enumerate(("primary", "secondary")):
            ax = axes[row, col]
            for key, label, color, marker, linestyle in methods:
                y = vals(rr, f"{side}_CM_total_{key}_mag_A") * 1e3
                ax.plot(x, y, color=color, linewidth=1.2 if key == "observed" else .85,
                        linestyle=linestyle, marker=marker, markersize=2.5, label=label)
            ax.set_title(f"{condition}  {side} CM total current", loc="left", fontsize=7)
            ax.grid(alpha=.2, linewidth=.4)
            ax.set_xlim(.05, 2.05)
    for ax in axes[1]:
        ax.set_xlabel("frequency (MHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("total terminal CM current magnitude (mA)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.025), fontsize=6.5)
    fig.tight_layout(rect=[0, .04, 1, 1])
    save(fig, "figure_2_total_cm_reconstruction")


if __name__ == "__main__":
    components()
    reconstruction()
