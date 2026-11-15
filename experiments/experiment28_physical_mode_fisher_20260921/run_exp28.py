"""EXP-028: Fisher audit of physically interpretable turn-level modes.

The candidate coordinates are defined before looking at the Fisher spectrum:
three spatial cross-winding-capacitance modes, one adjacent-turn mode, one
turn-to-reference mode, and two PSD-preserving inductance eigenmodes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E24 = ROOT.parent / "experiment24_fisher_identifiable_graph_modes_20260917"
E27 = ROOT.parent / "experiment27_online_modal_identification_20260920"
sys.path[:0] = [str(E24), str(E27)]

from run_exp24 import load_teachers, solve_port_np
from run_exp27 import FREQ

N = 8
MODE_NAMES = [
    "C_WW_lower",
    "C_WW_middle",
    "C_WW_upper",
    "C_IT_adjacent",
    "C_TC_reference",
    "L_mode_1",
    "L_mode_2",
]


def axial_positions(teacher: dict) -> np.ndarray:
    """Return normalized axial positions in winding order P1..P4,S1..S4."""
    # The present COMSOL family has ordered turns even when metadata are not
    # loaded by the legacy teacher reader.  Index-based positions preserve the
    # same lower/middle/upper partition and generalize to equal-turn windings.
    z = np.r_[np.linspace(-1.0, 1.0, 4), np.linspace(-1.0, 1.0, 4)]
    return z


def spatial_weights(x: float) -> np.ndarray:
    """Smooth lower/middle/upper partition of unity at axial coordinate x."""
    centers = np.array([-1.0, 0.0, 1.0])
    raw = np.exp(-0.5 * ((x - centers) / 0.55) ** 2)
    return raw / raw.sum()


def rebuild_physical(teacher: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Update C and L while preserving Maxwell-C and SPD-L structure."""
    z = np.asarray(z, float)
    if z.shape != (len(MODE_NAMES),):
        raise ValueError(f"expected {len(MODE_NAMES)} coordinates, got {z.shape}")

    c0 = np.asarray(teacher["C"], float)
    mutual = -c0.copy()
    np.fill_diagonal(mutual, 0.0)
    cref = c0.sum(axis=1)
    pos = axial_positions(teacher)

    for i in range(N):
        for j in range(i + 1, N):
            same_winding = (i < 4) == (j < 4)
            log_scale = 0.0
            if not same_winding:
                log_scale = float(spatial_weights(0.5 * (pos[i] + pos[j])) @ z[:3])
            elif abs((i % 4) - (j % 4)) == 1:
                log_scale = float(z[3])
            mutual[i, j] = mutual[j, i] = mutual[i, j] * math.exp(log_scale)

    cref = cref * math.exp(float(z[4]))
    c = -mutual
    np.fill_diagonal(c, cref + mutual.sum(axis=1))

    l0 = 0.5 * (np.asarray(teacher["L"], float) + np.asarray(teacher["L"], float).T)
    eig, vec = np.linalg.eigh(l0)
    eig = np.maximum(eig, 1e-12)
    ids = np.argsort(eig)[-2:]
    for k, idx in enumerate(ids):
        eig[idx] *= math.exp(float(z[5 + k]))
    l = (vec * eig) @ vec.T
    return c, 0.5 * (l + l.T)


def response_scale(y0: np.ndarray) -> np.ndarray:
    floor = 0.02 * np.linalg.norm(y0, axis=(1, 2), keepdims=True)
    return np.maximum(np.abs(y0), floor + 1e-12)


def response_feature(teacher: dict, z: np.ndarray) -> np.ndarray:
    y0 = solve_port_np(teacher["C"], teacher["L"], FREQ)
    c, l = rebuild_physical(teacher, z)
    q = (solve_port_np(c, l, FREQ) - y0) / response_scale(y0)
    return np.r_[q.real.ravel(), q.imag.ravel()]


def jacobian(teacher: dict, h: float = 5e-4) -> np.ndarray:
    p = len(MODE_NAMES)
    j = np.empty((8 * len(FREQ), p))
    for k in range(p):
        zp = np.zeros(p)
        zm = np.zeros(p)
        zp[k] = h
        zm[k] = -h
        j[:, k] = (response_feature(teacher, zp) - response_feature(teacher, zm)) / (2 * h)
    return j


def conditional_information(f: np.ndarray, i: int, ridge: float = 1e-12) -> tuple[float, float]:
    others = [k for k in range(f.shape[0]) if k != i]
    nuisance = f[np.ix_(others, others)]
    cross = f[i, others]
    value = float(f[i, i] - cross @ np.linalg.pinv(nuisance + ridge * np.eye(len(others))) @ cross.T)
    value = max(value, 0.0)
    return value, value / max(float(f[i, i]), 1e-30)


def subset_audit(j: np.ndarray, sizes=(3, 4, 5)) -> pd.DataFrame:
    rows = []
    for size in sizes:
        for ids in itertools.combinations(range(j.shape[1]), size):
            js = j[:, ids]
            s = np.linalg.svd(js, compute_uv=False)
            f = js.T @ js
            rows.append(
                {
                    "size": size,
                    "indices": ";".join(map(str, ids)),
                    "modes": ";".join(MODE_NAMES[i] for i in ids),
                    "sigma_min": float(s[-1]),
                    "condition_number": float(s[0] / max(s[-1], 1e-30)),
                    "logdet_fisher": float(np.linalg.slogdet(f + 1e-18 * np.eye(size))[1]),
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["size", "sigma_min"], ascending=[True, False])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="8,9,10,11", help="teacher indices used in the Fisher audit")
    ap.add_argument("--noise", type=float, default=0.003, help="relative noise std in normalized response space")
    args = ap.parse_args()

    graph_ids = [int(x) for x in args.graphs.split(",") if x.strip()]
    teachers = load_teachers()
    js = []
    per_graph = []
    for gid in graph_ids:
        j = jacobian(teachers[gid]) / args.noise
        js.append(j)
        s = np.linalg.svd(j, compute_uv=False)
        per_graph.extend(
            {"graph": gid, "mode_index": k + 1, "singular_value": float(value)}
            for k, value in enumerate(s)
        )
    j_all = np.vstack(js) / math.sqrt(len(js))
    f = j_all.T @ j_all
    norms = np.linalg.norm(j_all, axis=0)
    corr = f / np.maximum(np.outer(norms, norms), 1e-30)

    mode_rows = []
    for i, name in enumerate(MODE_NAMES):
        cond_info, unique_fraction = conditional_information(f, i)
        mode_rows.append(
            {
                "mode": name,
                "sensitivity_norm": float(norms[i]),
                "marginal_fisher": float(f[i, i]),
                "conditional_fisher": cond_info,
                "unique_information_fraction": unique_fraction,
                "max_abs_correlation": float(np.max(np.abs(np.delete(corr[i], i)))),
            }
        )
    mode_df = pd.DataFrame(mode_rows).sort_values("conditional_fisher", ascending=False)
    subset_df = subset_audit(j_all)
    best = subset_df.groupby("size", as_index=False).first()

    out = ROOT / "results"
    figdir = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    mode_df.to_csv(out / "mode_identifiability.csv", index=False)
    pd.DataFrame(corr, index=MODE_NAMES, columns=MODE_NAMES).to_csv(out / "mode_correlation.csv")
    subset_df.to_csv(out / "subset_audit.csv", index=False)
    best.to_csv(out / "recommended_subsets.csv", index=False)
    pd.DataFrame(per_graph).to_csv(out / "per_graph_singular_values.csv", index=False)

    s_all = np.linalg.svd(j_all, compute_uv=False)
    summary = {
        "experiment": "EXP-028",
        "scope": "simulation-only Fisher audit of seven physically predefined turn-level modes",
        "graphs": graph_ids,
        "frequencies_hz": FREQ.tolist(),
        "relative_noise_std": args.noise,
        "candidate_modes": MODE_NAMES,
        "aggregate_singular_values": s_all.tolist(),
        "recommended_subsets": {
            str(int(row["size"])): {
                "modes": row["modes"].split(";"),
                "sigma_min": float(row["sigma_min"]),
                "condition_number": float(row["condition_number"]),
            }
            for _, row in best.iterrows()
        },
        "interpretation_boundary": (
            "Selected modes are locally identifiable coordinates under the present COMSOL family, "
            "frequency set, two-port observation, scaling, and noise model; they are not universal modes."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.8))
    axs[0].barh(MODE_NAMES, norms)
    axs[0].set_title("Marginal sensitivity")
    axs[0].set_xlabel(r"$||J_i||_2 / \sigma_n$")
    axs[0].invert_yaxis()
    im = axs[1].imshow(np.abs(corr), vmin=0, vmax=1, cmap="magma")
    axs[1].set_xticks(range(len(MODE_NAMES)), MODE_NAMES, rotation=65, ha="right", fontsize=7)
    axs[1].set_yticks(range(len(MODE_NAMES)), MODE_NAMES, fontsize=7)
    axs[1].set_title("Mode correlation")
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    axs[2].semilogy(np.arange(1, len(s_all) + 1), s_all, "o-")
    axs[2].set_title("Aggregate identifiable spectrum")
    axs[2].set_xlabel("Mode index")
    axs[2].set_ylabel("Singular value")
    axs[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figdir / "exp28_physical_mode_fisher.png", dpi=280)
    fig.savefig(figdir / "exp28_physical_mode_fisher.pdf")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
