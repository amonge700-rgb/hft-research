"""Figures B/C: all frozen-test CM harmonics and fair H0-trained ablation."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

COLORS = {"reference": "#252525", "six": "#187A8C", "diagonal": "#C17030"}


def read_harmonics(mode: str):
    with (ROOT / f"per_harmonic_{mode}.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 40 and [int(row["harmonic"]) for row in rows] == list(range(1, 41))
    return rows


def save_bundle(fig, stem: str):
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.tiff", dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b():
    # The target band is the predeclared h1–20, not a peak-selected subset.
    datasets = [("H2: secondary bus +10%", read_harmonics("bus110")),
                ("H3: power-flow reversal", read_harmonics("power2"))]
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.20), sharex=True, sharey=True)
    for row_idx, (condition, all_rows) in enumerate(datasets):
        rows = all_rows[:20]
        x = np.array([float(row["frequency_Hz"]) / 1e6 for row in rows])
        for col_idx, side in enumerate(("primary", "secondary")):
            ax = axes[row_idx, col_idx]
            columns = (f"{side}_CM_reference_A", f"{side}_CM_six_pred_mag_A",
                       f"{side}_CM_three_pred_mag_A")
            values = [np.array([float(row[column]) * 1e3 for row in rows]) for column in columns]
            assert all(np.all(np.isfinite(y)) and np.all(y > 0) for y in values)
            ax.axvspan(1.05, 2.05, color="#E8EFF1", zorder=0)
            ax.plot(x, values[0], color=COLORS["reference"], marker="o", markersize=3.4,
                    linewidth=1.0, label="56-turn reference", zorder=4)
            ax.plot(x, values[1], color=COLORS["six"], marker="D", markersize=3.1,
                    fillstyle="none", linewidth=0.9, label="6-coordinate model", zorder=3)
            ax.plot(x, values[2], color=COLORS["diagonal"], marker="^", markersize=3.1,
                    fillstyle="none", linewidth=0.9, label="Symmetric CM/DM (3)", zorder=2)
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 2e1)
            ax.set_xlim(0.05, 2.05)
            ax.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0])
            ax.grid(axis="y", which="both", linewidth=0.35, alpha=0.35)
            ax.text(0.02, 0.97, "abcd"[row_idx * 2 + col_idx], transform=ax.transAxes,
                    fontweight="bold", fontsize=8, va="top")
            ax.set_title(f"{condition} | {side} CM", fontsize=7.4, pad=3)
            if col_idx == 0:
                ax.set_ylabel("CM harmonic magnitude (mA)")
            if row_idx == 1:
                ax.set_xlabel("PWM harmonic frequency (MHz)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=7)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.93, bottom=0.14, hspace=0.30, wspace=0.14)
    save_bundle(fig, "figure_B_cross_condition_CM_spectra")


def figure_c():
    with (ROOT / "B_CROSS_CONDITION_RESULTS.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 24
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.10), sharex=True, sharey=True)
    bands = (("h1_20", "0.1–2.0 MHz"), ("h11_20", "1.1–2.0 MHz"))
    sides = (("primary_CM", "Primary CM"), ("secondary_CM", "Secondary CM"))
    for ri, (band, band_label) in enumerate(bands):
        for ci, (side, side_label) in enumerate(sides):
            ax = axes[ri, ci]
            ax.axvspan(-0.5, 0.5, color="#F1F1F1", zorder=0)
            for mi, (model, color, label) in enumerate((
                    ("six", COLORS["six"], "6-coordinate model"),
                    ("diagonal_ablation", COLORS["diagonal"], "Symmetric CM/DM (3)"))):
                vals = []
                absolute = []
                for condition in ("H1", "H2", "H3"):
                    matches = [row for row in rows if row["band"] == band and row["side"] == side
                               and row["condition"] == condition and row["model"] == model]
                    assert len(matches) == 1
                    vals.append(float(matches[0]["complex_spectral_relative_error_percent"]))
                    absolute.append(float(matches[0]["absolute_complex_spectral_error_mA"]))
                xpos = np.arange(3) + (-0.18 if mi == 0 else 0.18)
                ax.bar(xpos, vals, width=0.32, color=color, label=label, zorder=2)
                for x, y, a in zip(xpos, vals, absolute):
                    ax.text(x, y + 0.07, f"{a:.2f}", ha="center", va="bottom", fontsize=5.5)
            ax.set_ylim(0, 8.2)
            ax.set_xlim(-0.5, 2.5)
            ax.set_xticks(np.arange(3), ["H1*", "H2", "H3"])
            ax.grid(axis="y", linewidth=0.35, alpha=0.35)
            ax.set_axisbelow(True)
            ax.text(0.02, 0.97, "abcd"[ri * 2 + ci], transform=ax.transAxes,
                    fontweight="bold", fontsize=8, va="top")
            ax.set_title(f"{band_label} | {side_label}", fontsize=7.4, pad=3)
            if ci == 0:
                ax.set_ylabel("Complex-spectrum error (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.015), fontsize=7)
    fig.text(0.5, 0.047, "Number above bar: absolute complex-spectrum error (mA); H1* is development evidence",
             ha="center", fontsize=6.1)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.93, bottom=0.17, hspace=0.27, wspace=0.17)
    save_bundle(fig, "figure_C_model_ablation")


if __name__ == "__main__":
    figure_b()
    figure_c()
