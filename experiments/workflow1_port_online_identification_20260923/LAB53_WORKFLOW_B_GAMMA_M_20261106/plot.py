"""Reproduce LAB53 prediction comparisons from run.py's unmodified outputs."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".deps"))
os.environ["MPLBACKEND"] = "Agg"
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

COLORS = {"observed": "#333333", "LAB51_fixed_six": "#74859b",
          "joint_unconstrained": "#c06543"}
LABELS = {"LAB51_fixed_six": "Fixed background",
          "joint_unconstrained": "Joint LS = joint PSD"}
CHANNELS = [("four_terminal", "Four-terminal"), ("primary_CM", "Primary CM"),
            ("secondary_CM", "Secondary CM"), ("primary_DM", "Primary DM"),
            ("secondary_DM", "Secondary DM")]


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    with (HERE / "results.json").open(encoding="utf-8") as f:
        results = json.load(f)
    with (HERE / "per_harmonic.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 3 * 20

    # Figure contract: two held-out operating points, h11-20 only (the frozen
    # LAB51 scoring band); h1-10 remain in the source CSV. PSD overlaps joint.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.9), sharex="col", layout="constrained")
    for col, (name, panel) in enumerate(zip(("H2", "H3"), ("a", "b"))):
        top, bottom = axes[:, col]
        subset = [r for r in rows if r["case"] == name and int(r["harmonic"]) >= 11]
        observed = [r for r in subset if r["model"] == "LAB51_fixed_six"]
        freq = np.array([float(r["frequency_MHz"]) for r in observed])
        top.plot(freq, [float(r["four_terminal_obs_mA"]) for r in observed],
                 color=COLORS["observed"], lw=1.5, label="Observed", zorder=3)
        for model in ("LAB51_fixed_six", "joint_unconstrained"):
            records = [r for r in subset if r["model"] == model]
            top.plot(freq, [float(r["four_terminal_pred_mA"]) for r in records],
                     color=COLORS[model], lw=1.0,
                     ls="--" if model == "LAB51_fixed_six" else ":",
                     marker="o" if model == "joint_unconstrained" else None,
                     markersize=2.0, label=LABELS[model])
            bottom.plot(freq, [float(r["four_terminal_abs_error_mA"]) for r in records],
                        color=COLORS[model], lw=1.3, marker="o", markersize=2.5,
                        label=LABELS[model])
        top.set(ylabel="Spectral norm (mA)", title=f"{panel}  {name}: frozen H0 parameters")
        bottom.set(xlabel="PWM harmonic frequency (MHz)",
                   ylabel="Complex error (mA)", xlim=(1.08, 2.02))
        bottom.set_xticks([1.1, 1.3, 1.5, 1.7, 1.9])
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(loc="upper right", fontsize=6)
    save(fig, "fig_prediction_spectrum")

    # The same held-out five-channel metric as LAB51, not a relabeled CM claim.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.45), sharey=True, layout="constrained")
    for ax, name, panel in zip(axes, ("H2", "H3"), ("a", "b")):
        pos = np.arange(len(CHANNELS))
        for offset, model in ((-0.17, "LAB51_fixed_six"), (0.17, "joint_unconstrained")):
            values = [results["scores"][name][model][key]["relative_error_pct"] for key, _ in CHANNELS]
            ax.bar(pos+offset, values, width=0.32, color=COLORS[model], label=LABELS[model])
        ax.set_xticks(pos, [title.replace(" ", "\n") for _, title in CHANNELS])
        ax.set(title=f"{panel}  {name}: h11-20", ylabel="Complex-harmonic norm error (%)")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper right", fontsize=6)
    save(fig, "fig_prediction_error")


if __name__ == "__main__":
    main()
