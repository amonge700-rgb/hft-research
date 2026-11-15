"""EXP-030: cost-constrained OED and Fisher-gated nonlinear validation."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E28 = ROOT.parent / "experiment28_physical_mode_fisher_20260921"
sys.path.insert(0, str(E28))
from run_exp28 import FREQ, MODE_NAMES, load_teachers, rebuild_physical

N = 8
BASE_PORTS = (0, 4)
WW_IDS = (0, 1, 2)
NUISANCE_IDS = (3, 4, 5, 6)
PRACTICAL_EIGENVALUE = 100.0
BOUNDS = np.array([[-0.22, 0.22]] * 5 + [[-0.14, 0.14]] * 2, float)


@dataclass(frozen=True)
class Channel:
    name: str
    kind: str
    node: int | None
    cost: float
    rel_noise: float
    bandwidth_hz: float
    load_pf: float = 0.0


CHANNELS = (
    Channel("tap_P2", "tap", 1, 1.0, 0.0060, 8.0e6, 1.5),
    Channel("tap_P3", "tap", 2, 1.0, 0.0060, 8.0e6, 1.5),
    Channel("tap_P4", "tap", 3, 1.0, 0.0065, 7.0e6, 1.8),
    Channel("tap_S2", "tap", 5, 1.0, 0.0060, 8.0e6, 1.5),
    Channel("tap_S3", "tap", 6, 1.0, 0.0060, 8.0e6, 1.5),
    Channel("tap_S4", "tap", 7, 1.0, 0.0065, 7.0e6, 1.8),
    Channel("ground_primary", "ground", None, 0.8, 0.0045, 5.0e6),
    Channel("ground_secondary", "ground", None, 0.8, 0.0045, 5.0e6),
)
CHANNEL_BY_NAME = {c.name: c for c in CHANNELS}


def incidence() -> np.ndarray:
    a = np.zeros((N, N))
    for offset in (0, 4):
        for k in range(4):
            a[offset + k, offset + k] = 1.0
            if k < 3:
                a[offset + k + 1, offset + k] = -1.0
    return a


def apply_loading(c: np.ndarray, design: tuple[str, ...]) -> np.ndarray:
    loaded = np.array(c, float, copy=True)
    for name in design:
        ch = CHANNEL_BY_NAME[name]
        if ch.kind == "tap" and ch.node is not None:
            loaded[ch.node, ch.node] += ch.load_pf * 1e-12
    return loaded


def nodal_admittance(c: np.ndarray, l: np.ndarray) -> np.ndarray:
    a = incidence()
    r = np.eye(N) * 2.2e-3
    return np.stack([
        a @ np.linalg.solve(r + 1j * 2 * np.pi * f * l, a.T)
        + 1j * 2 * np.pi * f * c
        for f in FREQ
    ])


def solve_internal(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    internal = tuple(i for i in range(N) if i not in BASE_PORTS)
    yports, transfers = [], []
    for yf in y:
        pp = yf[np.ix_(BASE_PORTS, BASE_PORTS)]
        pi = yf[np.ix_(BASE_PORTS, internal)]
        ip = yf[np.ix_(internal, BASE_PORTS)]
        ii = yf[np.ix_(internal, internal)]
        h = -np.linalg.solve(ii, ip)
        transfers.append(h)
        yports.append(pp + pi @ h)
    return np.stack(yports), np.stack(transfers)


def raw_observables(teacher: dict, z: np.ndarray, design: tuple[str, ...]) -> dict[str, np.ndarray]:
    c, l = rebuild_physical(teacher, z)
    c = apply_loading(c, design)
    y = nodal_admittance(c, l)
    y2, h = solve_internal(y)
    internal = tuple(i for i in range(N) if i not in BASE_PORTS)
    full_v = np.zeros((len(FREQ), N, 2), complex)
    full_v[:, 0, 0] = 1.0
    full_v[:, 4, 1] = 1.0
    full_v[:, internal, :] = h
    out = {"base": y2, "internal_v": full_v}
    cref = c.sum(axis=1)
    for name in design:
        ch = CHANNEL_BY_NAME[name]
        if ch.kind == "tap":
            out[name] = full_v[:, ch.node : ch.node + 1, :]
        else:
            nodes = slice(0, 4) if name.endswith("primary") else slice(4, 8)
            out[name] = np.stack([
                1j * 2 * np.pi * f * np.einsum("n,ne->e", cref[nodes], full_v[k, nodes])
                for k, f in enumerate(FREQ)
            ])[:, None, :]
    return out


def magnitude_scale(x0: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, x0.ndim))
    floor = 0.02 * np.linalg.norm(x0, axis=axes, keepdims=True)
    return np.maximum(np.abs(x0), floor + 1e-15)


def complex_vector(q: np.ndarray) -> np.ndarray:
    return np.r_[q.real.ravel(), q.imag.ravel()]


def noise_profile(shape: tuple[int, ...], rel_noise: float, bandwidth: float) -> np.ndarray:
    per_f = rel_noise * np.sqrt(1.0 + (FREQ / bandwidth) ** 2)
    n_per_f = int(np.prod(shape[1:]))
    one = np.repeat(per_f, n_per_f)
    return np.r_[one, one]


def feature_and_sigma(teacher: dict, z: np.ndarray, design: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(len(MODE_NAMES))
    cur = raw_observables(teacher, z, design)
    ref = raw_observables(teacher, zero, design)
    parts, sigmas = [], []
    q = (cur["base"] - ref["base"]) / magnitude_scale(ref["base"])
    parts.append(complex_vector(q))
    sigmas.append(noise_profile(q.shape, 0.0030, 12.0e6))
    for name in design:
        q = (cur[name] - ref[name]) / magnitude_scale(ref[name])
        parts.append(complex_vector(q))
        ch = CHANNEL_BY_NAME[name]
        sigmas.append(noise_profile(q.shape, ch.rel_noise, ch.bandwidth_hz))
    return np.concatenate(parts), np.concatenate(sigmas)


def jacobian(teacher: dict, design: tuple[str, ...], h: float = 5e-4) -> tuple[np.ndarray, np.ndarray]:
    p = len(MODE_NAMES)
    zero = np.zeros(p)
    _, sigma = feature_and_sigma(teacher, zero, design)
    cols = []
    for k in range(p):
        zp, zm = zero.copy(), zero.copy()
        zp[k], zm[k] = h, -h
        fp, _ = feature_and_sigma(teacher, zp, design)
        fm, _ = feature_and_sigma(teacher, zm, design)
        cols.append((fp - fm) / (2 * h) / sigma)
    return np.column_stack(cols), sigma


def conditional_matrix(j: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
    f = j.T @ j
    a = f[np.ix_(WW_IDS, WW_IDS)]
    b = f[np.ix_(WW_IDS, NUISANCE_IDS)]
    d = f[np.ix_(NUISANCE_IDS, NUISANCE_IDS)]
    out = a - b @ np.linalg.pinv(d + ridge * np.eye(len(NUISANCE_IDS))) @ b.T
    return 0.5 * (out + out.T)


def fisher_metrics(j: np.ndarray) -> dict[str, float | int]:
    eig = np.maximum(np.linalg.eigvalsh(conditional_matrix(j)), 0.0)
    return {
        "lambda_min": float(eig[0]),
        "lambda_mid": float(eig[1]),
        "lambda_max": float(eig[2]),
        "practical_rank": int(np.sum(eig >= PRACTICAL_EIGENVALUE)),
        "weakest_crlb_std": float(1.0 / math.sqrt(max(float(eig[0]), 1e-30))),
    }


def feasible_designs() -> list[tuple[str, ...]]:
    designs = [tuple()]
    for size in (1, 2):
        for subset in itertools.combinations([c.name for c in CHANNELS], size):
            if sum(CHANNEL_BY_NAME[x].cost for x in subset) <= 2.2:
                designs.append(subset)
    return designs


def audit_designs(teachers: list[dict], graph_ids: list[int]) -> pd.DataFrame:
    rows = []
    for design in feasible_designs():
        per_graph = []
        for gid in graph_ids:
            j, _ = jacobian(teachers[gid], design)
            m = fisher_metrics(j)
            per_graph.append(m)
            rows.append({
                "record": "per_graph", "design": "+".join(design) or "base",
                "channels": len(design), "cost": sum(CHANNEL_BY_NAME[x].cost for x in design),
                "graph": gid, **m,
            })
        rows.append({
            "record": "robust_summary", "design": "+".join(design) or "base",
            "channels": len(design), "cost": sum(CHANNEL_BY_NAME[x].cost for x in design),
            "graph": -1,
            "lambda_min": min(x["lambda_min"] for x in per_graph),
            "lambda_mid": min(x["lambda_mid"] for x in per_graph),
            "lambda_max": min(x["lambda_max"] for x in per_graph),
            "practical_rank": min(x["practical_rank"] for x in per_graph),
            "weakest_crlb_std": max(x["weakest_crlb_std"] for x in per_graph),
        })
    return pd.DataFrame(rows)


def internal_tasks(teacher: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, l = rebuild_physical(teacher, z)
    y = nodal_admittance(c, l)
    _, h = solve_internal(y)
    vmax = np.max(np.abs(h), axis=(1, 2))
    mutual = -c.copy()
    np.fill_diagonal(mutual, 0.0)
    ips = []
    for k, f in enumerate(FREQ):
        vp, vs = h[k, :3, 0], h[k, 3:, 0]
        vp = np.r_[1.0 + 0j, vp]
        vs = np.r_[0.0 + 0j, vs]
        block = mutual[:4, 4:]
        ips.append(np.linalg.norm(1j * 2 * np.pi * f * block * (vp[:, None] - vs[None, :])))
    return vmax, np.asarray(ips)


def project_ww_update(j: np.ndarray, dz: np.ndarray) -> tuple[np.ndarray, int]:
    cond = conditional_matrix(j)
    eig, vec = np.linalg.eigh(cond)
    keep = eig >= PRACTICAL_EIGENVALUE
    out = dz.copy()
    out[:3] = vec[:, keep] @ (vec[:, keep].T @ dz[:3]) if np.any(keep) else 0.0
    return out, int(np.sum(keep))


def invert_case(teacher: dict, design: tuple[str, ...], measured: np.ndarray, sigma: np.ndarray,
                gated: bool, starts: int = 5, steps: int = 12) -> tuple[np.ndarray, float, int]:
    j0, _ = jacobian(teacher, design)
    rng = np.random.default_rng(3030 + len(measured))
    candidates = [np.zeros(len(MODE_NAMES))]
    candidates += [rng.uniform(BOUNDS[:, 0] * 0.35, BOUNDS[:, 1] * 0.35) for _ in range(starts - 1)]
    if gated:
        candidates = [project_ww_update(j0, x)[0] for x in candidates]
    best_z, best_loss, best_rank = candidates[0], float("inf"), 0
    for start in candidates:
        z = start.copy()
        rank = 0
        for _ in range(steps):
            pred, _ = feature_and_sigma(teacher, z, design)
            r = (measured - pred) / sigma
            cols = []
            h = 5e-4
            for k in range(len(MODE_NAMES)):
                zp, zm = z.copy(), z.copy()
                zp[k] += h
                zm[k] -= h
                fp, _ = feature_and_sigma(teacher, zp, design)
                fm, _ = feature_and_sigma(teacher, zm, design)
                cols.append((fp - fm) / (2 * h) / sigma)
            j = np.column_stack(cols)
            lam = 1e-2
            dz = np.linalg.solve(j.T @ j + lam * np.eye(len(MODE_NAMES)), j.T @ r)
            if gated:
                dz, rank = project_ww_update(j0, dz)
            z = np.clip(z + dz, BOUNDS[:, 0], BOUNDS[:, 1])
            if gated:
                z, rank = project_ww_update(j0, z)
            if np.linalg.norm(dz) < 1e-5:
                break
        pred, _ = feature_and_sigma(teacher, z, design)
        loss = float(np.mean(((measured - pred) / sigma) ** 2))
        if loss < best_loss:
            best_z, best_loss, best_rank = z.copy(), loss, rank
    return best_z, best_loss, best_rank


def monte_carlo(teachers: list[dict], design: tuple[str, ...], graph_ids: list[int],
                cases: int, seeds: int) -> pd.DataFrame:
    rows = []
    for gid in graph_ids:
        teacher = teachers[gid]
        j, sigma = jacobian(teacher, design)
        fm = fisher_metrics(j)
        for seed in range(seeds):
            rng = np.random.default_rng(30000 + gid * 100 + seed)
            for case in range(cases):
                true = rng.uniform(BOUNDS[:, 0] * 0.70, BOUNDS[:, 1] * 0.70)
                clean, sigma = feature_and_sigma(teacher, true, design)
                measured = clean + rng.normal(0.0, sigma)
                vtrue, itrue = internal_tasks(teacher, true)
                for method in ("nominal", "physics", "fisher_gated"):
                    if method == "nominal":
                        est, loss, rank = np.zeros(len(MODE_NAMES)), float(np.mean((measured / sigma) ** 2)), 0
                    else:
                        est, loss, rank = invert_case(teacher, design, measured, sigma, method == "fisher_gated")
                    pred, _ = feature_and_sigma(teacher, est, design)
                    vest, iest = internal_tasks(teacher, est)
                    err = est - true
                    rows.append({
                        "graph": gid, "seed": seed, "case": case, "design": "+".join(design) or "base",
                        "method": method, "ww_rmse": float(np.sqrt(np.mean(err[:3] ** 2))),
                        "all_rmse": float(np.sqrt(np.mean(err ** 2))),
                        "ww_bias": float(np.mean(err[:3])), "ww_abs_q90_case": float(np.quantile(np.abs(err[:3]), .90)),
                        "ww_abs_q95_case": float(np.quantile(np.abs(err[:3]), .95)),
                        "response_error": float(np.linalg.norm(pred - clean) / max(np.linalg.norm(clean), 1e-12)),
                        "internal_voltage_error": float(np.linalg.norm(vest - vtrue) / max(np.linalg.norm(vtrue), 1e-12)),
                        "displacement_current_error": float(np.linalg.norm(iest - itrue) / max(np.linalg.norm(itrue), 1e-12)),
                        "boundary_hit": int(np.any(np.isclose(est, BOUNDS[:, 0], atol=1e-4) | np.isclose(est, BOUNDS[:, 1], atol=1e-4))),
                        "rejected": int(method == "fisher_gated" and rank < 3), "practical_rank": rank,
                        "loss": loss, "fisher_lambda_min": fm["lambda_min"],
                    })
    return pd.DataFrame(rows)


def plot_results(designs: pd.DataFrame, mc: pd.DataFrame, figdir: Path) -> None:
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
        "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
    })
    robust = designs[designs.record == "robust_summary"].sort_values("lambda_min", ascending=False).head(12)
    methods = ["nominal", "physics", "fisher_gated"]
    colors = {"nominal": "#9aa0a6", "physics": "#6baed6", "fisher_gated": "#d98c3f"}
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=.42, wspace=.34)
    ax0 = fig.add_subplot(gs[0, :])
    labels = robust.design.str.replace("ground_", "gnd_", regex=False)
    ypos = np.arange(len(robust))
    ax0.barh(ypos, robust.lambda_min, color="#527aa3")
    ax0.axvline(PRACTICAL_EIGENVALUE, color="#b24c3d", ls="--", label="practical threshold")
    ax0.set_xscale("log"); ax0.set_xlabel(r"Worst-geometry conditional $\lambda_{min}$")
    ax0.set_yticks(ypos, labels); ax0.invert_yaxis()
    ax0.legend(loc="lower right"); ax0.grid(axis="x", alpha=.2)
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    for ax, metric, ylabel in ((ax1, "ww_rmse", "WW coordinate RMSE"),
                               (ax2, "displacement_current_error", "Displacement-current error")):
        vals = [mc.loc[mc.method == m, metric].to_numpy() for m in methods]
        bp = ax.boxplot(vals, tick_labels=["nominal", "physics", "Fisher\ngated"], showfliers=False, patch_artist=True)
        for patch, m in zip(bp["boxes"], methods): patch.set_facecolor(colors[m])
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.2)
    for label, ax in zip("abc", (ax0, ax1, ax2)):
        ax.text(-.08, 1.05, label, transform=ax.transAxes, fontweight="bold", fontsize=9)
    figdir.mkdir(parents=True, exist_ok=True)
    stem = figdir / "exp30_fisher_gated_active_graph"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.cases, args.seeds = 2, 1
    tic = time.time()
    teachers = load_teachers()
    out, figdir = ROOT / "results", ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    designs = audit_designs(teachers, list(range(10)))
    designs.to_csv(out / "design_audit.csv", index=False)
    robust = designs[designs.record == "robust_summary"].sort_values("lambda_min", ascending=False)
    best_name = str(robust.iloc[0].design)
    best = tuple() if best_name == "base" else tuple(best_name.split("+"))
    heldout_rows = []
    for gid in (10, 11):
        j, _ = jacobian(teachers[gid], best)
        heldout_rows.append({"graph": gid, "design": best_name, **fisher_metrics(j)})
    heldout = pd.DataFrame(heldout_rows)
    heldout.to_csv(out / "heldout_fisher.csv", index=False)
    mc = monte_carlo(teachers, best, [10, 11], args.cases, args.seeds)
    mc.to_csv(out / "monte_carlo.csv", index=False)
    metrics = ["ww_rmse", "all_rmse", "ww_bias", "ww_abs_q90_case", "ww_abs_q95_case", "response_error",
               "internal_voltage_error", "displacement_current_error", "boundary_hit", "rejected"]
    agg = mc.groupby("method")[metrics].agg(["mean", "std", "median"])
    agg.to_csv(out / "method_summary.csv")
    method_summary = {
        method: {metric: float(mc.loc[mc.method == method, metric].mean()) for metric in metrics}
        for method in mc.method.unique()
    }
    summary = {
        "experiment": "EXP-030", "scope": "simulation-only cost-constrained active observation and gated inversion",
        "design_graphs": list(range(10)), "heldout_graphs": [10, 11], "candidate_channels": len(CHANNELS),
        "feasible_designs": int(len(robust)), "best_design": best_name,
        "best_design_cost": float(robust.iloc[0].cost),
        "design_worst_lambda_min": float(robust.iloc[0].lambda_min),
        "design_worst_crlb_std": float(robust.iloc[0].weakest_crlb_std),
        "heldout_worst_lambda_min": float(heldout.lambda_min.min()),
        "heldout_worst_crlb_std": float(heldout.weakest_crlb_std.max()),
        "heldout_practical_rank_min": int(heldout.practical_rank.min()),
        "acceptance": {
            "fisher_rank3": bool((heldout.practical_rank == 3).all()),
            "physics_ww_rmse_le_0p1": bool(method_summary["physics"]["ww_rmse"] <= .1),
            "gated_identification_pass": bool(
                (heldout.practical_rank == 3).all()
                and method_summary["fisher_gated"]["rejected"] == 0.0
                and method_summary["fisher_gated"]["ww_rmse"] <= .1
            ),
        },
        "methods": method_summary, "cases_per_seed_geometry": args.cases, "seeds": args.seeds,
        "runtime_seconds": time.time() - tic,
        "interpretation_boundary": "No free edge recovery. GNN is deferred until the physics/gating evidence contract is established.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(designs, mc, figdir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
