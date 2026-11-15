from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
import numpy as np


LAB = Path(__file__).resolve().parents[1]
FIG = LAB / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(LAB / "scripts"))
import lab41_core as core  # noqa: E402
import run_resolution_convergence as run  # noqa: E402
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
})


def save_figure(fig, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.tiff", dpi=600, bbox_inches="tight")


def read_csv(name: str) -> list[dict]:
    with (LAB / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    events = read_csv("EVENT_CATALOG.csv")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for case, marker in (("5ns", "o"), ("2ns", "s")):
        rows = [r for r in events if r["case"] == case]
        ax.scatter([float(r["t50_us"]) for r in rows], [float(r["t10_90_ns"]) for r in rows], label=case, marker=marker)
    ax.set(xlabel="independently detected t50 (us)", ylabel="10–90% transition time (ns)", title="Natural-edge timing changes with solver resolution")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); save_figure(fig, "01_event_timing"); plt.close(fig)

    results = read_csv("RESULTS.csv")
    methods = ["S2_physical", "S2_fixed26", "S4_physical", "S4_fixed153", "M1_full", "M1_fixed160", "E5_fixed160"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(methods)); width = .36
    for j, case in enumerate(("5ns", "2ns")):
        rows = {r["method"]: r for r in results if r["case"] == case}
        axes[0].bar(x + (j-.5)*width, [float(rows[m]["max_error_pct"]) for m in methods], width, label=case)
        axes[1].bar(x + (j-.5)*width, [float(rows[m]["normalized_condition"]) for m in methods], width, label=case)
    for ax in axes:
        ax.set_xticks(x, methods, rotation=35, ha="right"); ax.set_yscale("log"); ax.grid(axis="y", alpha=.3); ax.legend()
    axes[0].set_ylabel("max clean parameter error (%)"); axes[1].set_ylabel("normalized condition number")
    fig.tight_layout(); save_figure(fig, "02_clean_accuracy_condition"); plt.close(fig)

    trials = [r for r in read_csv("TRIAL_ESTIMATES.csv") if r["status"] == "ok"]
    scored = json.loads((LAB / "SCORED_RESULTS.json").read_text(encoding="utf-8"))
    truth = scored["truth_pF"]
    focus = ["S2_physical", "S4_physical", "M1_full", "E5_fixed160"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    for ax, method in zip(axes.flat, focus):
        for case in ("5ns", "2ns"):
            vals = []
            for r in trials:
                if r["method"] == method and r["case"] == case:
                    e = [abs(float(r[f"{c}_pF"]) - float(truth[c])) / float(truth[c]) * 100 for c in ("Cp", "Cs", "Cps")]
                    vals.append(max(e))
            ax.hist(vals, bins=22, alpha=.55, label=case)
        ax.set_title(method); ax.set_xlabel("max parameter error (%)"); ax.set_ylabel("count"); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); save_figure(fig, "03_common_noise_monte_carlo"); plt.close(fig)

    spec = read_csv("SPECTRUM.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for case in ("5ns", "2ns"):
        rows = [r for r in spec if r["case"] == case] if spec and "case" in spec[0] else []
        if not rows:
            rows = [r for r in spec if abs(float(r["dt_ns"]) - float(case[:-2])) < .1 and r["method"] == "S4_physical"]
        else:
            rows = [r for r in rows if r["method"] == "S4_physical"]
        axes[0].plot([int(r["harmonic"]) for r in rows], [float(r["relative_complex_error"]) for r in rows], label=case)
        axes[1].plot([int(r["harmonic"]) for r in rows], [float(r["BE_operator_abs_per_s"]) for r in rows], label=case)
    axes[0].set_yscale("log"); axes[0].set_ylabel("S4 complex spectral error"); axes[1].set_ylabel("|BE operator| (1/s)")
    for ax in axes: ax.set_xlabel("100 kHz harmonic"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); save_figure(fig, "04_spectrum_BE_operator"); plt.close(fig)

    estimates = json.loads((LAB / "ESTIMATES.json").read_text(encoding="utf-8"))["clean_estimates"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    colors = {"5ns": "#4472C4", "2ns": "#ED7D31"}
    primary = {r["case"]: r for r in events if r["type"] == "primary_rise" and 60 <= float(r["t50_us"]) < 70}
    secondary = {r["case"]: r for r in events if r["type"] == "secondary_rise" and 59 <= float(r["t50_us"]) < 60}
    axes[0].axvspan(-100, -75, color="#D9EAF7", alpha=.8, label="S4 pre window")
    axes[0].axvspan(-75, -50, color="#EEEEEE", alpha=.9, label="excluded gap")
    axes[0].axvspan(-50, 20, color="#FCE4D6", alpha=.7, label="S4 edge window")
    for y, case in enumerate(("5ns", "2ns")):
        p50 = float(primary[case]["t50_us"])
        x10 = (float(secondary[case]["t10_us"]) - p50) * 1000
        x50 = (float(secondary[case]["t50_us"]) - p50) * 1000
        x90 = (float(secondary[case]["t90_us"]) - p50) * 1000
        axes[0].plot([x10, x90], [y, y], lw=5, color=colors[case], solid_capstyle="round")
        axes[0].scatter([x50], [y], s=45, color=colors[case], edgecolor="white", zorder=3)
        axes[0].text(x90 + 2, y, f"{x50:.1f} ns", va="center", color=colors[case])
    axes[0].set_yticks([0, 1], ["5 ns", "2 ns"]); axes[0].set_xlim(-105, 20)
    axes[0].set_xlabel("secondary-rise time relative to primary-rise t50 (ns)")
    axes[0].set_title("A | Neighboring edge crosses the S4 window boundary", loc="left", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=7)

    x = np.arange(3); width = .34
    for j, case in enumerate(("5ns", "2ns")):
        norms = estimates[case]["S4_physical"]["diagnostics"]["column_norm_A_per_pF"]
        axes[1].bar(x + (j-.5)*width, norms, width, color=colors[case], label=case)
    axes[1].set_xticks(x, ["Cp", "Cs", "Cps"]); axes[1].set_yscale("log")
    axes[1].set_ylabel("absolute sensitivity norm (A/pF)")
    axes[1].set_title("B | Cs information collapses at 2 ns", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=.25); axes[1].legend()
    fig.suptitle("S4's apparent 5 ns robustness is boundary-dependent, not time-resolution converged", fontweight="bold")
    fig.tight_layout(); save_figure(fig, "05_S4_boundary_diagnostic"); plt.close(fig)

    raw = LAB / "raw"
    cases = {n: core.load_case(n, raw / f"ports_{n}.csv", raw / f"background_{n}.json") for n in ("5ns", "2ns")}
    clean = estimates
    line_colors = {"S4_physical": "#C44E52", "M1_full": "#4C72B0", "E5_fixed160": "#55A868"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex="col")
    for row, case_name in enumerate(("5ns", "2ns")):
        case = cases[case_name]
        detected = run.detect_all(case)
        event = run.event_in_cycle(detected, "primary_rise", 70, 80)
        cycle_start = core.nearest_index(case["data"][:, 0], 70e-6)
        cycle_stop = core.nearest_index(case["data"][:, 0], 80e-6)
        cycle = core.build_window(case, cycle_start, cycle_stop)
        ew, masks = run.event_window(case, event)
        for method in line_colors:
            caps = np.asarray(clean[case_name][method]["caps_pF"])
            pre = np.zeros(len(cycle["time"]), dtype=bool); pre[:max(4, round(50e-9 / case["bg"]["sample_dt_s"]))] = True
            state = core.pre_state(cycle, pre, caps)
            residual = cycle["A"] @ caps + cycle["B"][:, 0] * state - cycle["y"]
            n = len(cycle["time"])
            point_error = np.sqrt((residual[:n] ** 2 + residual[n:] ** 2) / 2)
            axes[row, 0].plot((cycle["time"] - 70e-6) * 1e6, np.maximum(point_error, 1e-15), lw=.8,
                              color=line_colors[method], label=method)
            event_state = core.pre_state(ew, masks["pre"], caps)
            event_residual = ew["A"] @ caps + ew["B"][:, 0] * event_state - ew["y"]
            en = len(ew["time"]); use = np.flatnonzero(masks["score"])
            event_error = np.sqrt((event_residual[use] ** 2 + event_residual[en + use] ** 2) / 2)
            axes[row, 1].plot((ew["time"][use] - event["t50_us"] * 1e-6) * 1e9, np.maximum(event_error, 1e-15), lw=1,
                              color=line_colors[method], label=method)
        axes[row, 0].set_ylabel(f"{case_name}\nRMS channel error (A)")
        axes[row, 0].set_yscale("log"); axes[row, 1].set_yscale("log")
        axes[row, 0].grid(alpha=.2); axes[row, 1].grid(alpha=.2)
    axes[0, 0].set_title("A | Held-out 70–80 us cycle", loc="left", fontweight="bold")
    axes[0, 1].set_title("B | Held-out primary-rise event", loc="left", fontweight="bold")
    axes[1, 0].set_xlabel("time from cycle start (us)"); axes[1, 1].set_xlabel("time from event t50 (ns)")
    axes[0, 1].legend(fontsize=7)
    fig.suptitle("Prediction stability must be checked separately from clean parameter recovery", fontweight="bold")
    fig.tight_layout(); save_figure(fig, "06_holdout_prediction_errors"); plt.close(fig)

    fisher_methods = ["S2_fixed26", "S4_fixed153", "M1_fixed160"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    styles = {"5ns": "#4472C4", "2ns": "#ED7D31"}
    method_styles = {"S2_fixed26": ("o", "-"), "S4_fixed153": ("s", "--"), "M1_fixed160": ("^", ":")}
    for panel, method in enumerate(fisher_methods):
        offset = (panel - 1) * .08
        for case_name in ("5ns", "2ns"):
            color = styles[case_name]; marker, linestyle = method_styles[method]
            sv = clean[case_name][method]["diagnostics"]["normalized_singular"]
            fe = clean[case_name][method]["fisher"]["normalized_fisher_eigenvalues"]
            axes[0].plot(np.arange(1, 4) + offset, np.maximum(sv, 1e-15), marker=marker, linestyle=linestyle, color=color, alpha=.85)
            axes[1].plot(np.arange(1, 4) + offset, np.maximum(fe, 1e-15), marker=marker, linestyle=linestyle, color=color, alpha=.85)
    axes[0].set_title("A | nuisance-projected design", loc="left", fontweight="bold")
    axes[1].set_title("B | covariance-aware Fisher", loc="left", fontweight="bold")
    axes[0].set_ylabel("normalized singular value"); axes[1].set_ylabel("normalized Fisher eigenvalue")
    for ax in axes:
        ax.set_xlabel("ordered direction"); ax.set_xticks([1, 2, 3]); ax.set_yscale("log"); ax.grid(alpha=.25)
    legend_handles = [Line2D([0], [0], color=styles[c], lw=2, label=c) for c in ("5ns", "2ns")]
    legend_handles += [Line2D([0], [0], color="#555555", marker=method_styles[m][0], linestyle=method_styles[m][1], label=m)
                       for m in fisher_methods]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=6.2, bbox_to_anchor=(.5, -.01))
    fig.suptitle("Rank alone hides the loss of absolute information under fixed budgets", fontweight="bold")
    fig.tight_layout(rect=(0, .11, 1, 1)); save_figure(fig, "07_singular_fisher_comparison"); plt.close(fig)
    print(json.dumps({"status": "ok", "figures": 7}))


if __name__ == "__main__":
    main()

