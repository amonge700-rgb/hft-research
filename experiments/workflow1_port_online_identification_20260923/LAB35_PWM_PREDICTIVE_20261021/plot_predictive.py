"""Plot the numerical DAB waveform and held-out spectral residuals."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.linewidth": 0.8, "axes.spines.right": False, "axes.spines.top": False,
    "legend.frameon": False,
})
COLORS = {"no_C": "#a9adb5", "low10": "#4477aa", "Fisher10": "#d18b32",
          "full20": "#895d9f", "full_56turn_BE": "#34896a"}
LABELS = {"no_C": "No C", "low10": "LS first 10", "Fisher10": "Fisher 10",
          "full20": "LS first 20", "full_56turn_BE": "Full 56-turn BE"}


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    edge = np.genfromtxt(HERE / "edge_curves.csv", delimiter=",", names=True)
    spectra = np.genfromtxt(HERE / "spectra.csv", delimiter=",", names=True)
    assert len(edge) == 2000 and len(spectra) == 40
    time = edge["time_us"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex="col")
    for col, (side, voltage_col) in enumerate((("primary", "vp_diff_V"),
                                               ("secondary", "vs_diff_V"))):
        # Locate one edge from voltage alone; leave 80 samples at each boundary.
        candidate = np.arange(80, len(time) - 80)
        index = candidate[np.argmax(np.abs(np.diff(edge[voltage_col])[candidate]))]
        shown = np.abs(time - time[index]) <= 0.35
        x = time[shown] - time[index]
        for row, (suffix, factor, observed_col) in enumerate((
            ("band_A", 1, f"{side}_observed_band_A"),
            ("heldout_A", 1e3, f"{side}_observed_heldout_A"),
        )):
            axes[row, col].plot(x, factor * edge[observed_col][shown],
                                color="#1c2430", lw=1.35, label="Observation")
            for name, color in COLORS.items():
                axes[row, col].plot(x, factor * edge[f"{side}_{name}_{suffix}"][shown],
                                    color=color, lw=0.9, alpha=0.93, label=LABELS[name])
            axes[row, col].grid(alpha=0.18)
        axes[0, col].set_title(f"{chr(97 + col)}) {side.capitalize()} natural edge")
        axes[1, col].set_title(f"{chr(99 + col)}) Held-out 2.1–4 MHz")
        axes[1, col].set_xlabel("Time from voltage edge (µs)")
    axes[0, 0].set_ylabel("Band-limited current (A)")
    axes[1, 0].set_ylabel("Held-out current (mA)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("One numerical 100-kHz DAB condition | 0.1–4 MHz", y=1.01, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.99))
    save(fig, "edge_comparison")

    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.axvspan(0.5, 20.5, color="#e9edf2", zorder=-2)
    ax.axvspan(20.5, 40.5, color="#f9f1e8", zorder=-2)
    for name, color in COLORS.items():
        residual = spectra[f"{name}_residual_norm_A"]
        ax.plot(spectra["harmonic"], np.maximum(residual, 1e-12),
                marker="o", markersize=2, lw=0.85, color=color, label=LABELS[name])
    ax.axvline(20.5, color="#657485", lw=0.7, ls=":")
    ax.set(yscale="log", xlim=(0.5, 40.5), xlabel="100-kHz harmonic index",
           ylabel="Two-current complex residual (A)",
           title="e) Absolute residual by harmonic | h21–40 held out for all methods")
    ax.grid(alpha=0.18, which="both")
    ax.legend(ncol=3, loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "harmonic_residual")


if __name__ == "__main__":
    main()
