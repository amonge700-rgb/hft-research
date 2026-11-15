"""Editable two-panel physical/model schematic for the workflow-B manuscript."""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.top": False, "axes.spines.right": False,
})


def box(ax, x, y, w, h, title, subtitle="", color="#EAF1F4"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.012",
                           edgecolor="#35566A", facecolor=color, linewidth=0.9)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.62 if subtitle else 0.5), title,
            ha="center", va="center", fontsize=7.1, fontweight="bold")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=6.3)


def arrow(ax, start, end, color="#35566A"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.9, color=color))


def panel_a(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.01, 0.98, "a", weight="bold", fontsize=8, va="top")
    box(ax, 0.04, 0.40, 0.22, 0.25, "Primary\nbridge", "normal PWM")
    box(ax, 0.39, 0.36, 0.22, 0.33, "Four-terminal\nHFT", "56-turn reference", "#F5F2E9")
    box(ax, 0.74, 0.40, 0.22, 0.25, "Secondary\nbridge", "normal PWM")
    for y, positive in [(0.61, True), (0.43, False)]:
        ax.plot([0.26, 0.39], [y, y], color="#35566A", lw=1.1)
        ax.plot([0.61, 0.74], [y, y], color="#35566A", lw=1.1)
        ax.scatter([0.37, 0.63], [y, y], s=14, color="#187A8C", zorder=4)
        ax.text(0.31, y + (0.045 if positive else -0.060),
                "$p+$" if positive else "$p-$", ha="center", fontsize=7)
        ax.text(0.69, y + (0.045 if positive else -0.060),
                "$s+$" if positive else "$s-$", ha="center", fontsize=7)
    ax.text(0.5, 0.19, "Synchronized $v_{p+},v_{p-},v_{s+},v_{s-}$ and four port currents",
            ha="center", fontsize=6.8)
    ax.text(0.5, 0.08, "Measurement plane at transformer terminals (numerical study)",
            ha="center", fontsize=6.2, color="#555555")


def panel_b(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.01, 0.98, "b", weight="bold", fontsize=8, va="top")
    box(ax, 0.03, 0.56, 0.19, 0.24, r"Terminal $\mathbf{v}$", "four potentials")
    box(ax, 0.29, 0.56, 0.19, 0.24, r"$\mathbf{u}=T\mathbf{v}$", r"$d_p,\ d_s,\ c$")
    box(ax, 0.56, 0.56, 0.24, 0.24, r"$W=\frac{1}{2}\mathbf{u}^T M\mathbf{u}$", "six symmetric entries", "#F5F2E9")
    box(ax, 0.56, 0.17, 0.24, 0.20, r"$\mathbf{i}_C=T^TM\dot{\mathbf{u}}$", "four terminal currents")
    box(ax, 0.03, 0.17, 0.45, 0.20, "Magnetic + ground paths",
        "fixed numerical background", "#F3F3F3")
    arrow(ax, (0.22, 0.68), (0.29, 0.68))
    arrow(ax, (0.48, 0.68), (0.56, 0.68))
    arrow(ax, (0.68, 0.56), (0.68, 0.37))
    arrow(ax, (0.48, 0.27), (0.56, 0.27))
    ax.text(0.90, 0.63, "$M_{ij}=M_{ji}$", fontsize=7, ha="center")
    ax.text(0.90, 0.39, "3 diagonal +\n3 coupling", fontsize=6.7, ha="center", va="center")
    ax.text(0.50, 0.05, "Symmetric CM/DM baseline: set the three off-diagonal terms to zero",
            fontsize=6.4, ha="center")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.20, 2.75))
    panel_a(axes[0])
    panel_b(axes[1])
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.03, top=0.98, wspace=0.08)
    stem = OUT / "figure_A_DAB_CM_DM_model"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
