"""Python figures from LAB69B exported results; no simulated plotting placeholders."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight")
    fig.savefig(HERE / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(HERE / f"{name}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    fit = result["fit_and_prediction"]
    labels = ["H0 fit", "H2 frozen", "H3 frozen"]
    keys = ["H0_cycle8", "H2_cycle8", "H3_cycle8"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(3.504, 2.835), layout="constrained")
    for shift, model, color, name in [(-.25, "background", "#999999", "Fixed background"),
                                     (0, "symmetric3", "#b39c77", "Symmetric 3"),
                                     (.25, "six", "#557b95", "Six coefficients")]:
        vals = [fit["conditions"][key][model]["four"]["h11_20"]["relative_pct"] for key in keys]
        ax.bar(x+shift, vals, width=.23, color=color, label=name)
        if model == "six":
            for xx, val in zip(x+shift, vals):
                ax.text(xx, val+1.0, f"{val:.1f}", ha="center", fontsize=7)
    bounds = [fit["KCL_error_lower_bound"][key]["h11_20"]["minimum_relative_pct"] for key in keys]
    ax.scatter(x, bounds, marker="_", s=250, color="black", label="KCL lower bound", zorder=4)
    ax.axhline(5, color="#a75b53", ls="--", lw=1, label="5% target")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Four-terminal complex error (%)")
    ax.set_ylim(0, 57)
    ax.legend(loc="upper left", fontsize=6.5, ncols=2)
    ax.set_title("1.1–2 MHz; virtual offline anchors", fontsize=9)
    save(fig, "frozen_prediction")

    data = np.genfromtxt(HERE / "offline_frozen_prediction.csv", names=True, delimiter=",", dtype=None, encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 1, figsize=(3.504, 4.134), layout="constrained")
    for ax, term, title in zip(axes, ("oc_p", "sc_p"), ("Primary open circuit", "Primary short circuit")):
        rows = data[data["termination"] == term]
        freq = rows["frequency_Hz"]
        ref = rows["Zref_re_ohm"]+1j*rows["Zref_im_ohm"]
        pred = rows["Zpred_re_ohm"]+1j*rows["Zpred_im_ohm"]
        ax.loglog(freq, abs(ref), color="#333333", lw=1.5, label="Virtual instrument")
        ax.loglog(freq, abs(pred), color="#557b95", lw=1.2, ls="--", label="Frozen six-coefficient model")
        ax.axvspan(100, 1000, color="#dddddd", alpha=.5)
        ax.set_ylabel("Impedance magnitude (Ω)")
        ax.set_title(title, fontsize=9)
        ax.grid(which="major", alpha=.18)
    axes[0].legend(fontsize=6.5)
    axes[1].set_xlabel("Frequency (Hz)")
    save(fig, "offline_impedance")


if __name__ == "__main__":
    main()
