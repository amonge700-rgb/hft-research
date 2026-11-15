"""EXP-031: task-participation versus axial geometric C_WW modes."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E28 = ROOT.parent / "experiment28_physical_mode_fisher_20260921"
E30 = ROOT.parent / "experiment30_fisher_gated_active_graph_20260923"
sys.path[:0] = [str(E28), str(E30)]

from run_exp28 import FREQ, axial_positions, load_teachers, spatial_weights
from run_exp30 import (
    BASE_PORTS, BOUNDS, CHANNEL_BY_NAME, MODE_NAMES, N, NUISANCE_IDS,
    PRACTICAL_EIGENVALUE, WW_IDS, apply_loading, complex_vector, incidence,
    magnitude_scale, nodal_admittance, noise_profile, solve_internal,
)

CROSS_PAIRS = tuple((i, j) for i in range(4) for j in range(4, 8))
DESIGN = ("tap_P2", "tap_P4")


def normalized_basis(basis: np.ndarray) -> np.ndarray:
    """Give every coordinate unit RMS edge-log magnitude one."""
    basis = np.asarray(basis, float)
    norms = np.sqrt(np.mean(basis * basis, axis=0, keepdims=True))
    return basis / np.maximum(norms, 1e-12)


def geometric_basis(teacher: dict) -> np.ndarray:
    pos = axial_positions(teacher)
    rows = [spatial_weights(0.5 * (pos[i] + pos[j])) for i, j in CROSS_PAIRS]
    return normalized_basis(np.asarray(rows))


def rebuild_with_basis(teacher: dict, z: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, float)
    c0 = np.asarray(teacher["C"], float)
    mutual = -c0.copy()
    np.fill_diagonal(mutual, 0.0)
    cref = c0.sum(axis=1)
    log_edges = basis @ z[:3]
    for value, (i, j) in zip(log_edges, CROSS_PAIRS):
        mutual[i, j] = mutual[j, i] = mutual[i, j] * math.exp(float(value))
    for i in range(N):
        for j in range(i + 1, N):
            if (i < 4) == (j < 4) and abs((i % 4) - (j % 4)) == 1:
                mutual[i, j] = mutual[j, i] = mutual[i, j] * math.exp(float(z[3]))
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


def full_internal_state(c: np.ndarray, l: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = nodal_admittance(c, l)
    _, h = solve_internal(y)
    internal = tuple(i for i in range(N) if i not in BASE_PORTS)
    v = np.zeros((len(FREQ), N, 2), complex)
    v[:, 0, 0] = 1.0
    v[:, 4, 1] = 1.0
    v[:, internal, :] = h
    mutual = -c.copy()
    np.fill_diagonal(mutual, 0.0)
    currents, energies = [], []
    for k, f in enumerate(FREQ):
        edge_v = np.stack([v[k, i] - v[k, j] for i, j in CROSS_PAIRS])
        edge_c = np.asarray([mutual[i, j] for i, j in CROSS_PAIRS])[:, None]
        currents.append(1j * 2 * np.pi * f * edge_c * edge_v)
        energies.append(0.5 * edge_c * np.abs(edge_v) ** 2)
    return v, np.stack(currents), np.stack(energies)


def task_feature_edge(teacher: dict, edge_delta: np.ndarray) -> np.ndarray:
    # Rebuild all cross edges directly for the task-basis derivation.
    mutual = -np.asarray(teacher["C"], float).copy()
    np.fill_diagonal(mutual, 0.0)
    cref = np.asarray(teacher["C"], float).sum(axis=1)
    for value, (i, j) in zip(edge_delta, CROSS_PAIRS):
        mutual[i, j] = mutual[j, i] = mutual[i, j] * math.exp(float(value))
    c = -mutual
    np.fill_diagonal(c, cref + mutual.sum(axis=1))
    v, current, energy = full_internal_state(c, np.asarray(teacher["L"], float))
    v0, current0, energy0 = full_internal_state(np.asarray(teacher["C"], float), np.asarray(teacher["L"], float))
    internal = (1, 2, 3, 5, 6, 7)
    qv = (v[:, internal] - v0[:, internal]) / magnitude_scale(v0[:, internal])
    inode, inode0 = np.zeros((len(FREQ), N, 2), complex), np.zeros((len(FREQ), N, 2), complex)
    for e, (i, j) in enumerate(CROSS_PAIRS):
        inode[:, i] += current[:, e]; inode[:, j] -= current[:, e]
        inode0[:, i] += current0[:, e]; inode0[:, j] -= current0[:, e]
    qi = (inode - inode0) / magnitude_scale(inode0)
    pos = axial_positions(teacher)
    weights = np.asarray([spatial_weights(0.5 * (pos[i] + pos[j])) for i, j in CROSS_PAIRS])
    ereg = np.einsum("ec,fex->fcx", weights, energy)
    ereg0 = np.einsum("ec,fex->fcx", weights, energy0)
    qe = (ereg - ereg0) / magnitude_scale(ereg0)
    # Equal family weighting prevents the largest raw block from dominating.
    blocks = [complex_vector(qv) / math.sqrt(qv.size), complex_vector(qi) / math.sqrt(qi.size), qe.ravel() / math.sqrt(qe.size)]
    return np.concatenate(blocks)


def derive_task_basis(teachers: list[dict], graph_ids=range(8), h: float = 5e-4) -> tuple[np.ndarray, np.ndarray]:
    matrices = []
    for gid in graph_ids:
        cols = []
        for e in range(len(CROSS_PAIRS)):
            ep, em = np.zeros(len(CROSS_PAIRS)), np.zeros(len(CROSS_PAIRS))
            ep[e], em[e] = h, -h
            cols.append((task_feature_edge(teachers[gid], ep) - task_feature_edge(teachers[gid], em)) / (2 * h))
        matrices.append(np.column_stack(cols))
    j = np.vstack(matrices) / math.sqrt(len(matrices))
    _, singular, vh = np.linalg.svd(j, full_matrices=False)
    basis = normalized_basis(vh[:3].T)
    # Deterministic sign for stable files and plots.
    for k in range(3):
        if basis[np.argmax(np.abs(basis[:, k])), k] < 0:
            basis[:, k] *= -1
    return basis, singular


def raw_observables(teacher: dict, z: np.ndarray, basis: np.ndarray) -> dict[str, np.ndarray]:
    c, l = rebuild_with_basis(teacher, z, basis)
    c = apply_loading(c, DESIGN)
    y = nodal_admittance(c, l)
    y2, h = solve_internal(y)
    internal = tuple(i for i in range(N) if i not in BASE_PORTS)
    v = np.zeros((len(FREQ), N, 2), complex)
    v[:, 0, 0] = 1.0
    v[:, 4, 1] = 1.0
    v[:, internal, :] = h
    return {"base": y2, "tap_P2": v[:, 1:2], "tap_P4": v[:, 3:4]}


def measurement(teacher: dict, z: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(7)
    cur, ref = raw_observables(teacher, z, basis), raw_observables(teacher, zero, basis)
    parts, sigmas = [], []
    q = (cur["base"] - ref["base"]) / magnitude_scale(ref["base"])
    parts.append(complex_vector(q)); sigmas.append(noise_profile(q.shape, .003, 12e6))
    for name in DESIGN:
        q = (cur[name] - ref[name]) / magnitude_scale(ref[name])
        ch = CHANNEL_BY_NAME[name]
        parts.append(complex_vector(q)); sigmas.append(noise_profile(q.shape, ch.rel_noise, ch.bandwidth_hz))
    return np.concatenate(parts), np.concatenate(sigmas)


def jacobian(teacher: dict, basis: np.ndarray, z: np.ndarray | None = None, h: float = 5e-4) -> tuple[np.ndarray, np.ndarray]:
    z = np.zeros(7) if z is None else np.asarray(z, float)
    _, sigma = measurement(teacher, z, basis)
    cols = []
    for k in range(7):
        zp, zm = z.copy(), z.copy(); zp[k] += h; zm[k] -= h
        fp, _ = measurement(teacher, zp, basis); fm, _ = measurement(teacher, zm, basis)
        cols.append((fp - fm) / (2 * h) / sigma)
    return np.column_stack(cols), sigma


def conditional_matrix(j: np.ndarray) -> np.ndarray:
    f = j.T @ j
    a = f[np.ix_(WW_IDS, WW_IDS)]
    b = f[np.ix_(WW_IDS, NUISANCE_IDS)]
    d = f[np.ix_(NUISANCE_IDS, NUISANCE_IDS)]
    q = a - b @ np.linalg.pinv(d + 1e-9 * np.eye(4)) @ b.T
    return 0.5 * (q + q.T)


def fisher_metrics(j: np.ndarray) -> dict:
    eig = np.maximum(np.linalg.eigvalsh(conditional_matrix(j)), 0.0)
    return {"lambda_min": float(eig[0]), "lambda_mid": float(eig[1]), "lambda_max": float(eig[2]),
            "practical_rank": int(np.sum(eig >= PRACTICAL_EIGENVALUE)),
            "weakest_crlb_std": float(1 / math.sqrt(max(float(eig[0]), 1e-30)))}


def task_metrics(teacher: dict, z: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, l = rebuild_with_basis(teacher, z, basis)
    v, current, energy = full_internal_state(c, l)
    internal = (1, 2, 3, 5, 6, 7)
    return np.max(np.abs(v[:, internal]), axis=(1, 2)), np.linalg.norm(current, axis=(1, 2)), np.sum(energy, axis=(1, 2))


def gate_state(j0: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, int]:
    eig, vec = np.linalg.eigh(conditional_matrix(j0)); keep = eig >= PRACTICAL_EIGENVALUE
    out = z.copy(); out[:3] = vec[:, keep] @ (vec[:, keep].T @ z[:3]) if np.any(keep) else 0.0
    return out, int(np.sum(keep))


def invert(teacher: dict, basis: np.ndarray, measured: np.ndarray, sigma: np.ndarray, gated: bool) -> tuple[np.ndarray, int]:
    j0, _ = jacobian(teacher, basis)
    rng = np.random.default_rng(31031 + len(measured))
    starts = [np.zeros(7)] + [rng.uniform(BOUNDS[:, 0] * .3, BOUNDS[:, 1] * .3) for _ in range(3)]
    if gated: starts = [gate_state(j0, z)[0] for z in starts]
    best, best_loss, best_rank = starts[0], float("inf"), 0
    for z0 in starts:
        z = z0.copy(); rank = 0
        for _ in range(10):
            pred, _ = measurement(teacher, z, basis); r = (measured - pred) / sigma
            j, _ = jacobian(teacher, basis, z)
            dz = np.linalg.solve(j.T @ j + 1e-2 * np.eye(7), j.T @ r)
            z = np.clip(z + dz, BOUNDS[:, 0], BOUNDS[:, 1])
            if gated: z, rank = gate_state(j0, z)
            if np.linalg.norm(dz) < 1e-5: break
        pred, _ = measurement(teacher, z, basis)
        loss = float(np.mean(((measured - pred) / sigma) ** 2))
        if loss < best_loss: best, best_loss, best_rank = z.copy(), loss, rank
    return best, best_rank


def run_mc(teachers: list[dict], bases: dict[str, dict[int, np.ndarray]], cases: int, seeds: int) -> pd.DataFrame:
    rows = []
    for basis_name, per_graph in bases.items():
        for gid in (10, 11):
            basis = per_graph[gid]; teacher = teachers[gid]
            j0, sigma = jacobian(teacher, basis); fm = fisher_metrics(j0)
            for seed in range(seeds):
                rng = np.random.default_rng(31000 + gid * 100 + seed)
                for case in range(cases):
                    true = rng.uniform(BOUNDS[:, 0] * .65, BOUNDS[:, 1] * .65)
                    clean, sigma = measurement(teacher, true, basis)
                    measured = clean + rng.normal(0, sigma)
                    vt, it, et = task_metrics(teacher, true, basis)
                    for method in ("nominal", "physics", "fisher_gated"):
                        if method == "nominal": est, rank = np.zeros(7), 0
                        else: est, rank = invert(teacher, basis, measured, sigma, method == "fisher_gated")
                        pred, _ = measurement(teacher, est, basis); ve, ie, ee = task_metrics(teacher, est, basis)
                        err = est - true
                        rows.append({"basis": basis_name, "graph": gid, "seed": seed, "case": case, "method": method,
                            "target_rmse": float(np.sqrt(np.mean(err[:3] ** 2))), "all_rmse": float(np.sqrt(np.mean(err ** 2))),
                            "response_error": float(np.linalg.norm(pred-clean)/max(np.linalg.norm(clean),1e-12)),
                            "internal_voltage_error": float(np.linalg.norm(ve-vt)/max(np.linalg.norm(vt),1e-12)),
                            "displacement_current_error": float(np.linalg.norm(ie-it)/max(np.linalg.norm(it),1e-12)),
                            "electric_energy_error": float(np.linalg.norm(ee-et)/max(np.linalg.norm(et),1e-12)),
                            "boundary_hit": int(np.any(np.isclose(est, BOUNDS[:,0],atol=1e-4)|np.isclose(est,BOUNDS[:,1],atol=1e-4))),
                            "rejected": int(method=="fisher_gated" and rank<3), "practical_rank": rank,
                            "lambda_min": fm["lambda_min"]})
    return pd.DataFrame(rows)


def plot_results(fisher: pd.DataFrame, mc: pd.DataFrame, basis: np.ndarray, figdir: Path) -> None:
    import matplotlib as mpl; mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,"axes.spines.right":False,
        "axes.spines.top":False,"legend.frameon":False})
    fig = plt.figure(figsize=(7.2,5.3)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.05],hspace=.38,wspace=.35)
    ax0=fig.add_subplot(gs[0,0]); ax1=fig.add_subplot(gs[0,1]); ax2=fig.add_subplot(gs[1,:])
    im=ax0.imshow(basis,aspect="auto",cmap="coolwarm",vmin=-np.max(abs(basis)),vmax=np.max(abs(basis)))
    ax0.set_yticks(range(16),[f"{i+1}-{j-3}" for i,j in CROSS_PAIRS]); ax0.set_xticks(range(3),["task 1","task 2","task 3"])
    ax0.set_title("Task-participation edge basis"); fig.colorbar(im,ax=ax0,fraction=.05)
    for name,group in fisher.groupby("basis"):
        ax1.scatter(group.graph,np.maximum(group.lambda_min,1e-14),label=name,s=28)
    ax1.axhline(PRACTICAL_EIGENVALUE,color="#b24c3d",ls="--",label="threshold")
    ax1.set_yscale("log"); ax1.set_xlabel("Held-out geometry"); ax1.set_ylabel(r"Conditional $\lambda_{min}$"); ax1.legend(); ax1.grid(alpha=.2)
    subset=mc[mc.method=="physics"]; labels=[]; vals=[]; colors=[]
    for b,c in (("geometric","#8ea9c1"),("task","#d98c3f")):
        for metric,label in (("target_rmse","coordinate RMSE"),("displacement_current_error","current error"),("electric_energy_error","energy error")):
            vals.append(subset.loc[subset.basis==b,metric]); labels.append(f"{b}\n{label}"); colors.append(c)
    bp=ax2.boxplot(vals,tick_labels=labels,showfliers=False,patch_artist=True)
    for p,c in zip(bp["boxes"],colors): p.set_facecolor(c)
    ax2.tick_params(axis="x",labelsize=6); ax2.set_ylabel("Relative error / coordinate RMSE"); ax2.grid(axis="y",alpha=.2)
    for label,ax in zip("abc",(ax0,ax1,ax2)): ax.text(-.12,1.05,label,transform=ax.transAxes,fontweight="bold",fontsize=9)
    figdir.mkdir(parents=True,exist_ok=True); stem=figdir/"exp31_task_participation_modes"
    fig.savefig(stem.with_suffix(".svg"),bbox_inches="tight"); fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"),dpi=600,bbox_inches="tight"); fig.savefig(stem.with_suffix(".png"),dpi=300,bbox_inches="tight"); plt.close(fig)


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--cases",type=int,default=12); ap.add_argument("--seeds",type=int,default=3); ap.add_argument("--quick",action="store_true")
    a=ap.parse_args();
    if a.quick: a.cases,a.seeds=2,1
    tic=time.time(); teachers=load_teachers(); task_basis,spectrum=derive_task_basis(teachers)
    bases={"geometric":{g:geometric_basis(teachers[g]) for g in range(12)},"task":{g:task_basis for g in range(12)}}
    fisher_rows=[]
    for name,per_graph in bases.items():
        for gid in (8,9,10,11):
            j,_=jacobian(teachers[gid],per_graph[gid]); fisher_rows.append({"basis":name,"graph":gid,"split":"development" if gid<10 else "heldout",**fisher_metrics(j)})
    fisher=pd.DataFrame(fisher_rows); mc=run_mc(teachers,bases,a.cases,a.seeds)
    out=ROOT/"results"; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(task_basis,index=[f"P{i+1}-S{j-3}" for i,j in CROSS_PAIRS],columns=["task_mode_1","task_mode_2","task_mode_3"]).to_csv(out/"task_basis.csv")
    pd.DataFrame({"index":np.arange(1,len(spectrum)+1),"singular_value":spectrum}).to_csv(out/"task_spectrum.csv",index=False)
    fisher.to_csv(out/"fisher_comparison.csv",index=False); mc.to_csv(out/"monte_carlo.csv",index=False)
    summary_methods=mc.groupby(["basis","method"])[["target_rmse","response_error","internal_voltage_error","displacement_current_error","electric_energy_error","boundary_hit","rejected"]].mean()
    summary_methods.to_csv(out/"method_summary.csv")
    held=fisher[fisher.split=="heldout"]
    result={"experiment":"EXP-031","basis_training_graphs":list(range(8)),"development_graphs":[8,9],"heldout_graphs":[10,11],
        "measurement_design":"tap_P2+tap_P4","task_singular_values":spectrum[:6].tolist(),
        "heldout":{name:{"worst_lambda_min":float(g.lambda_min.min()),"worst_crlb_std":float(g.weakest_crlb_std.max()),"min_practical_rank":int(g.practical_rank.min())} for name,g in held.groupby("basis")},
        "methods":{"|".join(idx):{k:float(v) for k,v in row.items()} for idx,row in summary_methods.iterrows()},
        "gnn_gate_pass":bool(held[held.basis=="task"].practical_rank.min()>0),"cases_per_seed_geometry":a.cases,"seeds":a.seeds,"runtime_seconds":time.time()-tic,
        "interpretation_boundary":"Task modes are learned from internal-task sensitivities on teachers 0-7, not from held-out measurements or labels."}
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    plot_results(fisher[fisher.split=="heldout"],mc,task_basis,ROOT/"figures"); print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
