"""EXP-029: rank gain from auxiliary observations for physical HFT modes."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E28 = ROOT.parent / "experiment28_physical_mode_fisher_20260921"
sys.path.insert(0, str(E28))

from run_exp28 import FREQ, MODE_NAMES, load_teachers, rebuild_physical

N = 8
BASE_PORTS = (0, 4)
TAP_NODES = (1, 2, 3, 5, 6, 7)
TAP_LABELS = {1: "P2", 2: "P3", 3: "P4", 5: "S2", 6: "S3", 7: "S4"}
WW_IDS = (0, 1, 2)
NUISANCE_IDS = (3, 4, 5, 6)


def incidence() -> np.ndarray:
    a = np.zeros((N, N))
    for offset in (0, 4):
        for k in range(4):
            a[offset + k, offset + k] = 1.0
            if k < 3:
                a[offset + k + 1, offset + k] = -1.0
    return a


def nodal_admittance(c: np.ndarray, l: np.ndarray) -> np.ndarray:
    a = incidence()
    r = np.eye(N) * 2.2e-3
    ans = []
    for f in FREQ:
        ans.append(a @ np.linalg.solve(r + 1j * 2 * np.pi * f * l, a.T) + 1j * 2 * np.pi * f * c)
    return np.stack(ans)


def kron_response(y: np.ndarray, ports: tuple[int, ...]) -> np.ndarray:
    internal = tuple(i for i in range(N) if i not in ports)
    out = []
    for yf in y:
        pp = yf[np.ix_(ports, ports)]
        if not internal:
            out.append(pp)
            continue
        pi = yf[np.ix_(ports, internal)]
        ip = yf[np.ix_(internal, ports)]
        ii = yf[np.ix_(internal, internal)]
        out.append(pp - pi @ np.linalg.solve(ii, ip))
    return np.stack(out)


def internal_voltage_transfer(y: np.ndarray, taps: tuple[int, ...]) -> np.ndarray:
    """High-impedance tap voltage per unit independent two-port excitation."""
    internal = tuple(i for i in range(N) if i not in BASE_PORTS)
    tap_rows = [internal.index(t) for t in taps]
    out = []
    for yf in y:
        ii = yf[np.ix_(internal, internal)]
        ip = yf[np.ix_(internal, BASE_PORTS)]
        h = -np.linalg.solve(ii, ip)
        out.append(h[tap_rows])
    return np.stack(out)


def channel_scale(x0: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, x0.ndim))
    floor = 0.02 * np.linalg.norm(x0, axis=axes, keepdims=True)
    return np.maximum(np.abs(x0), floor + 1e-12)


def normalized_delta(x: np.ndarray, x0: np.ndarray) -> np.ndarray:
    q = (x - x0) / channel_scale(x0)
    return np.r_[q.real.ravel(), q.imag.ravel()]


def raw_observables(teacher: dict, z: np.ndarray) -> dict[str, np.ndarray]:
    c, l = rebuild_physical(teacher, z)
    y = nodal_admittance(c, l)
    y2 = kron_response(y, BASE_PORTS)
    ones = np.ones(2)
    asym = np.array([1.0, -0.35])
    obs = {
        "base": y2,
        "common": np.einsum("i,fij,j->f", ones, y2, ones)[:, None],
        "asymmetric": np.einsum("fij,j->fi", y2, asym),
    }
    for tap in TAP_NODES:
        obs[f"tap_{TAP_LABELS[tap]}"] = internal_voltage_transfer(y, (tap,))
        obs[f"third_{TAP_LABELS[tap]}"] = kron_response(y, BASE_PORTS + (tap,))
    return obs


def feature(teacher: dict, z: np.ndarray, design: str) -> np.ndarray:
    zero = np.zeros(len(MODE_NAMES))
    current = raw_observables(teacher, z)
    baseline = raw_observables(teacher, zero)
    parts = [normalized_delta(current["base"], baseline["base"])]
    if design == "base":
        return parts[0]
    if design == "base_plus_common":
        parts.append(normalized_delta(current["common"], baseline["common"]))
    elif design == "base_plus_asymmetric":
        parts.append(normalized_delta(current["asymmetric"], baseline["asymmetric"]))
    elif design.startswith("base_plus_tap_"):
        key = design.removeprefix("base_plus_")
        parts.append(normalized_delta(current[key], baseline[key]))
    elif design.startswith("third_"):
        return normalized_delta(current[design], baseline[design])
    else:
        raise ValueError(f"unknown design: {design}")
    return np.concatenate(parts)


def jacobian(teacher: dict, design: str, h: float = 5e-4) -> np.ndarray:
    p = len(MODE_NAMES)
    cols = []
    for k in range(p):
        zp = np.zeros(p)
        zm = np.zeros(p)
        zp[k] = h
        zm[k] = -h
        cols.append((feature(teacher, zp, design) - feature(teacher, zm, design)) / (2 * h))
    return np.column_stack(cols)


def conditional_ww_fisher(j: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    f = j.T @ j
    a = f[np.ix_(WW_IDS, WW_IDS)]
    b = f[np.ix_(WW_IDS, NUISANCE_IDS)]
    d = f[np.ix_(NUISANCE_IDS, NUISANCE_IDS)]
    schur = a - b @ np.linalg.pinv(d + ridge * np.eye(len(NUISANCE_IDS))) @ b.T
    schur = 0.5 * (schur + schur.T)
    eig = np.linalg.eigvalsh(schur)
    if eig[-1] > 0:
        eig[np.abs(eig) < 1e-11 * eig[-1]] = 0.0
    return np.maximum(eig, 0.0)


def numerical_rank(values: np.ndarray, rtol: float = 1e-6) -> int:
    values = np.asarray(values)
    return int(np.sum(values > rtol * max(float(values.max()), 1e-30)))


def metrics(j: np.ndarray) -> tuple[dict, np.ndarray]:
    s = np.linalg.svd(j, compute_uv=False)
    ww = j[:, WW_IDS]
    fww = ww.T @ ww
    norms = np.linalg.norm(ww, axis=0)
    corr = fww / np.maximum(np.outer(norms, norms), 1e-30)
    max_corr = max(abs(corr[0, 1]), abs(corr[0, 2]), abs(corr[1, 2]))
    ceig = conditional_ww_fisher(j)
    return {
        "ww_conditional_lambda_min": float(ceig[0]),
        "ww_conditional_lambda_max": float(ceig[-1]),
        "ww_conditional_effective_rank": numerical_rank(ceig),
        "ww_practical_rank_at_10pct_std": int(np.sum(ceig >= 100.0)),
        "ww_weakest_crlb_std": float(1.0 / math.sqrt(max(float(ceig[0]), 1e-30))),
        "ww_max_abs_correlation": float(max_corr),
        "overall_sigma_min": float(s[-1]),
        "overall_condition_number": float(s[0] / max(s[-1], 1e-30)),
        "overall_effective_rank": numerical_rank(s),
    }, ceig


def all_designs() -> list[str]:
    return [
        "base",
        "base_plus_common",
        "base_plus_asymmetric",
        *[f"base_plus_tap_{TAP_LABELS[t]}" for t in TAP_NODES],
        *[f"third_{TAP_LABELS[t]}" for t in TAP_NODES],
    ]


def design_class(name: str) -> str:
    if name == "base":
        return "baseline"
    if name in ("base_plus_common", "base_plus_asymmetric"):
        return "derived_two_port"
    if "tap" in name:
        return "passive_tap"
    return "third_port"


def plot_results(df: pd.DataFrame, spectra: pd.DataFrame, figdir: Path) -> None:
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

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
    order = df.sort_values("ww_conditional_lambda_min", ascending=False)["design"].tolist()
    d = df.set_index("design").loc[order]
    colors = {"baseline": "#8b8f97", "derived_two_port": "#8fb8c8", "passive_tap": "#dfa65b", "third_port": "#4c78a8"}
    bar_colors = [colors[x] for x in d["class"]]

    fig = plt.figure(figsize=(7.2, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.65, 1.0], hspace=0.34, wspace=0.38)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    ypos = np.arange(len(d))
    ax0.barh(ypos, np.maximum(d["ww_conditional_lambda_min"], 1e-14), color=bar_colors, height=0.72)
    ax0.set_xscale("log")
    ax0.set_xlabel(r"Conditional WW $\lambda_{\min}$")
    ax0.set_yticks(ypos, [x.replace("base_plus_", "+") for x in order])
    ax0.invert_yaxis()
    ax0.axvline(max(float(df.loc[df.design == "base", "ww_conditional_lambda_min"].iloc[0]), 1e-14), color="#555555", ls="--", lw=0.9)
    ax0.grid(axis="x", alpha=0.22)

    for cls, group in df.groupby("class", sort=False):
        ax1.scatter(group["ww_max_abs_correlation"], group["ww_weakest_crlb_std"], s=38, color=colors[cls], label=cls.replace("_", " "), edgecolor="white", linewidth=0.5)
    ax1.set_xlabel("Max. |correlation| among WW modes")
    ax1.set_ylabel("Weakest-direction CRLB std")
    ax1.set_xlim(0, 1.02)
    ax1.set_yscale("log")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=6)

    selected = ["base", "base_plus_common", df[df["class"] == "passive_tap"].sort_values("ww_conditional_lambda_min").iloc[-1]["design"], df[df["class"] == "third_port"].sort_values("ww_conditional_lambda_min").iloc[-1]["design"]]
    for name in selected:
        q = spectra[spectra.design == name].sort_values("eigen_index")
        ax2.semilogy(q["eigen_index"], np.maximum(q["eigenvalue"], 1e-14), "o-", label=name.replace("base_plus_", "+"))
    ax2.set_xlabel("Conditional WW eigenvalue index")
    ax2.set_ylabel("Eigenvalue")
    ax2.set_xticks([1, 2, 3])
    ax2.grid(alpha=0.22)
    ax2.legend(fontsize=6)

    for label, ax in zip("abc", (ax0, ax1, ax2)):
        ax.text(-0.08, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.suptitle("Auxiliary observations and axial cross-winding-capacitance identifiability", y=0.995, fontsize=9)
    figdir.mkdir(parents=True, exist_ok=True)
    stem = figdir / "exp29_auxiliary_observation_rank"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="8,9,10,11")
    ap.add_argument("--noise", type=float, default=0.003)
    args = ap.parse_args()
    graph_ids = [int(x) for x in args.graphs.split(",") if x.strip()]
    teachers = load_teachers()
    rows, spectrum_rows = [], []
    for design in all_designs():
        js = [jacobian(teachers[g], design) / args.noise for g in graph_ids]
        j_all = np.vstack(js) / math.sqrt(len(js))
        row, ceig = metrics(j_all)
        row.update({"design": design, "class": design_class(design), "observation_dimension": int(j_all.shape[0])})
        rows.append(row)
        spectrum_rows.extend({"design": design, "eigen_index": i + 1, "eigenvalue": float(v)} for i, v in enumerate(ceig))
    df = pd.DataFrame(rows)
    spectra = pd.DataFrame(spectrum_rows)
    base_value = float(df.loc[df.design == "base", "ww_conditional_lambda_min"].iloc[0])
    df["ww_lambda_min_gain_vs_base"] = df["ww_conditional_lambda_min"] / max(base_value, 1e-30)
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "design_metrics.csv", index=False)
    spectra.to_csv(out / "conditional_ww_spectra.csv", index=False)

    best = {}
    for cls in ("derived_two_port", "passive_tap", "third_port"):
        r = df[df["class"] == cls].sort_values("ww_conditional_lambda_min", ascending=False).iloc[0]
        best[cls] = {
            "design": r["design"],
            "ww_conditional_lambda_min": float(r["ww_conditional_lambda_min"]),
            "gain_vs_base": float(r["ww_lambda_min_gain_vs_base"]),
            "ww_conditional_effective_rank": int(r["ww_conditional_effective_rank"]),
            "ww_practical_rank_at_10pct_std": int(r["ww_practical_rank_at_10pct_std"]),
            "ww_weakest_crlb_std": float(r["ww_weakest_crlb_std"]),
            "ww_max_abs_correlation": float(r["ww_max_abs_correlation"]),
        }
    base = df[df.design == "base"].iloc[0]
    summary = {
        "experiment": "EXP-029",
        "scope": "simulation-only local Fisher audit of ideal auxiliary observations",
        "graphs": graph_ids,
        "frequencies_hz": FREQ.tolist(),
        "relative_noise_std_per_normalized_complex_channel": args.noise,
        "baseline": {
            "ww_conditional_lambda_min": float(base["ww_conditional_lambda_min"]),
            "ww_conditional_effective_rank": int(base["ww_conditional_effective_rank"]),
            "ww_practical_rank_at_10pct_std": int(base["ww_practical_rank_at_10pct_std"]),
            "ww_weakest_crlb_std": float(base["ww_weakest_crlb_std"]),
            "ww_max_abs_correlation": float(base["ww_max_abs_correlation"]),
        },
        "best_by_class": best,
        "interpretation_boundary": (
            "Tap and third-port channels are ideal, non-loading observations with equal normalized noise. "
            "Common-mode and asymmetric-drive channels are derived from the already complete two-port admittance matrix."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(df, spectra, ROOT / "figures")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
