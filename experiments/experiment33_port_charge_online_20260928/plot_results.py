"""Reproduce the EXP-033 evidence figures from saved outputs (Python only)."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})
BLUE = "#33658A"
ORANGE = "#D98537"
RED = "#B24745"
GRAY = "#69737C"


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def waveforms():
    z = np.load(ROOT / "results" / "representative_signals.npz")
    t = z["time"] * 1e6
    v = z["voltage_measured"]
    i = z["current_measured"] * 1e3
    # Show the same natural switching interval used by the estimator.
    idx = np.r_[np.arange(len(t)-35, len(t)), np.arange(0, 650)]
    tt = np.where(idx > len(t)//2, t[idx]-50, t[idx])
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True,
                           gridspec_kw={"hspace": 0.12})
    ax[0].plot(tt, v[0, idx], color=BLUE, lw=1.3, label="primary voltage")
    ax[0].plot(tt, v[1, idx], color=ORANGE, lw=1.3, label="secondary voltage")
    ax[0].set_ylabel("Differential voltage (V)")
    ax[0].legend(loc="upper left", ncol=2)
    ax[1].plot(tt, i[0, idx], color=BLUE, lw=1.1, label="primary net current")
    ax[1].plot(tt, i[1, idx], color=ORANGE, lw=1.1, label="secondary net current")
    ax[1].set_ylabel("Winding net current (mA)")
    ax[1].set_xlabel("Time relative to primary edge (µs)")
    ax[1].legend(loc="upper right", ncol=2)
    for a in ax:
        a.axvline(0, color=GRAY, ls="--", lw=.8)
        a.axvline(20/360/20e3*1e6, color=GRAY, ls=":", lw=.8)
        a.grid(alpha=.15)
    ax[0].text(.01, .92, "a", transform=ax[0].transAxes, weight="bold")
    ax[1].text(.01, .92, "b", transform=ax[1].transAxes, weight="bold")
    save(fig, "fig1_measured_edges")


def outcome():
    data = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    groups = data["groups"]
    cases = ["nominal", "cap_change", "ground_change", "shape_change",
             "invisible_change", "magnetic_leak", "coss_pickup"]
    labels = ["Nominal", "+30% cross C", "Ground C changed", "Cross C redistributed",
              "Invisible +40 pF", "0.2% magnetic leak", "Coss pickup"]
    one = {g["case"]: g for g in groups if g["mode"] == "one_period"}
    avg = {g["case"]: g for g in groups if g["mode"] == "average64"}
    ypos = np.arange(len(cases))
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax[0].barh(ypos + .18, [100*one[c]["C_error_p95"] for c in cases],
               height=.32, color=GRAY, label="one cycle")
    ax[0].barh(ypos - .18, [100*avg[c]["C_error_p95"] for c in cases],
               height=.32, color=[BLUE if avg[c]["pass"] else RED for c in cases],
               label="64-cycle average")
    ax[0].axvline(10, color=RED, ls="--", lw=.8)
    ax[0].set_yticks(ypos, labels)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Total C absolute relative error, 95th percentile (%)")
    ax[0].legend(loc="lower right")
    ax[0].grid(axis="x", alpha=.15)
    bars = ax[1].barh(ypos, [100*avg[c]["acceptance"] for c in cases],
                      color=[BLUE if avg[c]["pass"] else RED for c in cases], height=.5)
    ax[1].set_yticks(ypos, [""]*len(cases))
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, 115)
    ax[1].set_xlabel("64-cycle gate acceptance (%)")
    for b in bars:
        ax[1].text(b.get_width()+2, b.get_y()+b.get_height()/2,
                   f"{b.get_width():.0f}%", va="center", fontsize=7)
    ax[0].text(.01, .98, "a", transform=ax[0].transAxes, weight="bold", va="top")
    ax[1].text(.01, .98, "b", transform=ax[1].transAxes, weight="bold", va="top")
    save(fig, "fig2_accuracy_and_gate")


def distributions():
    with (ROOT / "results" / "trials.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = ["nominal", "cap_change", "shape_change", "invisible_change", "magnetic_leak"]
    labels = ["Nominal", "Uniform +30%", "Redistribution", "Invisible +40 pF", "Magnetic leak"]
    colors = [BLUE, BLUE, RED, RED, RED]
    fig, ax = plt.subplots(figsize=(7.1, 3.9))
    for j, case in enumerate(cases):
        subset = [r for r in rows if r["case"] == case and r["mode"] == "average64"]
        assert len(subset) == 100
        true = float(subset[0]["true_C"])
        est = np.array([float(r["estimated_C"]) for r in subset])
        ax.scatter(np.full(100, j) + np.linspace(-.12, .12, 100), est,
                   s=6, color=colors[j], alpha=.32, rasterized=True)
        ax.hlines(true, j-.30, j+.30, colors="black", lw=1.5)
        ax.plot(j, np.median(est), marker="D", color=colors[j], ms=5)
    ax.set_xticks(np.arange(len(cases)), labels, rotation=14, ha="right")
    ax.set_ylabel("Estimated total cross-winding C (pF)")
    ax.set_ylim(0, 205)
    ax.grid(axis="y", alpha=.15)
    ax.text(.02, .96, "Dots: 100 seeds / case; diamond: median; black line: true total",
            transform=ax.transAxes, va="top", fontsize=7)
    save(fig, "fig3_conditional_total_failure")


def comsol_prior():
    with (ROOT / "results" / "comsol_prior_audit.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(7.1, 3.9))
    for row in rows:
        x = float(row["true_cross_C_pF"])
        y = float(row["calibrated_C_pF"])
        offset = float(row["z_offset_s_mm"])
        ax.scatter(x, y, color=ORANGE if offset else BLUE, marker="o" if offset else "s", s=34)
        ax.annotate(row["sample_id"].split("_")[0], (x, y), xytext=(3, 3),
                    textcoords="offset points", fontsize=6)
    ax.plot([0, 14], [0, 14], color=GRAY, ls="--", lw=.8)
    ax.set_xlim(0, 14)
    ax.set_xlabel("COMSOL cross-winding branch sum (pF)")
    ax.set_ylabel("Total inferred using one geometry ratio (pF)")
    ax.text(.02, .96, "Orange: offset geometry; blue: aligned geometry",
            transform=ax.transAxes, va="top", fontsize=7)
    ax.grid(alpha=.15)
    save(fig, "fig4_comsol_prior_audit")


if __name__ == "__main__":
    waveforms()
    outcome()
    distributions()
    comsol_prior()
