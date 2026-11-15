"""WF1: geometry-held-out Cx estimation from one normal PWM operating point."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "experiment34_comsol_edge_physical_identification_20260928" / "run.py"
spec = importlib.util.spec_from_file_location("exp34", SOURCE)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)
OUT = ROOT / "results"
SEEDS = 16
torch.set_num_threads(1)
torch.manual_seed(41)


def physics_basis(dev, skew):
    v = exp.sensor(exp.voltage(skew))
    zero = np.zeros(5)
    base = exp.features(exp.sensor(exp.response(dev, zero, v)), "edge_time_all")
    columns = []
    for k in range(5):
        dz = zero.copy()
        dz[k] = .002
        columns.append((exp.features(exp.sensor(exp.response(dev, dz, v)), "edge_time_all") - base) / .002)
    j = np.column_stack(columns)
    scale = np.linalg.norm(j, axis=0)
    nuisance = j[:, [0, 1, 3, 4]]
    residual_cx = j[:, 2] - nuisance @ np.linalg.lstsq(nuisance, j[:, 2], rcond=1e-9)[0]
    fisher_std = 1 / max(np.linalg.norm(residual_cx), 1e-12)
    return v, base, j, scale, fisher_std


def make_row(dev, skew, seed, basis):
    v, base, j, scale, fisher_std = basis
    rng = np.random.default_rng(410000 + seed + (10000 if skew else 0) + 100 * int(dev["name"][1:3]))
    truth = np.log(np.r_[rng.uniform(.8, 1.2, 3), rng.uniform(.9, 1.1), rng.uniform(.97, 1.03)])
    true_cx = exp.totals(dev, truth)[2]
    y = exp.sensor(exp.response(dev, truth, v))
    vm = v * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, .0002 / 8, v.shape)
    ym = y * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, exp.NOISE[:, None], y.shape)
    # Voltage-channel gain and noise are propagated through the forward baseline.
    measured_base = exp.features(exp.sensor(exp.response(dev, np.zeros(5), vm)), "edge_time_all")
    residual = exp.features(ym, "edge_time_all") - measured_base
    z = np.linalg.lstsq(j / scale, residual, rcond=1e-9)[0] / scale
    z = np.clip(z, -.5, .5)
    unexplained = residual - j @ z
    score = j.T @ residual / scale
    feat = np.r_[z, score / np.sqrt(len(residual)), np.linalg.norm(unexplained) / np.sqrt(len(residual)),
                 np.log10(max(fisher_std, 1e-12)), float(skew)]
    base_cx = exp.totals(dev, np.zeros(5))[2]
    return dict(device=dev["name"], skew_ns="20/30" if skew else "0/0", seed=seed,
                cx_true_pF=true_cx, cx_nominal_pF=base_cx,
                cx_physics_pF=base_cx * np.exp(z[2]),
                fisher_relative_sd=fisher_std, heldout_residual=np.linalg.norm(unexplained) / np.sqrt(len(residual)),
                target_residual=truth[2] - z[2], feature=feat)


def train_mlp(rows, return_model=False):
    tr = [r for r in rows if int(r["device"][1:3]) <= 7]
    va = [r for r in rows if 8 <= int(r["device"][1:3]) <= 9]
    xtr = np.array([r["feature"] for r in tr], dtype=np.float32)
    xva = np.array([r["feature"] for r in va], dtype=np.float32)
    mean, sd = xtr.mean(0), xtr.std(0)
    sd = np.maximum(sd, 1e-5)
    xtr = torch.from_numpy((xtr - mean) / sd)
    xva = torch.from_numpy((xva - mean) / sd)
    ytr = torch.tensor([r["target_residual"] for r in tr], dtype=torch.float32)[:, None]
    yva = torch.tensor([r["target_residual"] for r in va], dtype=torch.float32)[:, None]
    net = nn.Sequential(nn.Linear(xtr.shape[1], 24), nn.Tanh(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
    best, state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(400):
        net.train()
        opt.zero_grad()
        loss = ((net(xtr) - ytr) ** 2).mean()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val = ((net(xva) - yva) ** 2).mean().item()
        if val < best - 1e-7:
            best, best_epoch, stale = val, epoch, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 40:
                break
    net.load_state_dict(state)
    net.eval()
    xall = torch.from_numpy((np.array([r["feature"] for r in rows], dtype=np.float32) - mean) / sd)
    with torch.no_grad():
        correction = net(xall).numpy().ravel()
    audit = dict(best_epoch=best_epoch, validation_residual_mse=best,
                 train_n=len(tr), validation_n=len(va))
    return (correction, audit, (net, mean, sd)) if return_model else (correction, audit)


def summarize(rows):
    out = []
    for skew in ["20/30", "0/0"]:
        sub = [r for r in rows if r["split"] == "test" and r["skew_ns"] == skew]
        for method in ["nominal", "physics", "hybrid", "gated_physics", "gated_hybrid"]:
            err = np.array([abs(r[f"cx_{method}_pF"] - r["cx_true_pF"]) / r["cx_true_pF"] for r in sub])
            accepted = np.array([r["fisher_accept"] if method.startswith("gated") else method != "nominal" for r in sub])
            out.append(dict(skew_ns=skew, method=method, n=len(sub), median=float(np.median(err)),
                            p95=float(np.quantile(err, .95)), max=float(err.max()),
                            accepted=int(accepted.sum()), false_accept=int(((err > .10) & accepted).sum()),
                            false_accept_rate=float(((err > .10) & accepted).mean())))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    with (exp.DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        names = [r["sample_id"] for r in csv.DictReader(f)]
    assert len(names) == 12
    rows = []
    for i, name in enumerate(names):
        dev = exp.load_device(name)
        for skew in [True, False]:
            basis = physics_basis(dev, skew)
            for seed in range(SEEDS):
                rows.append(make_row(dev, skew, seed, basis))
        print(f"device {i+1}/12 {name}", flush=True)
    correction, training = train_mlp(rows)
    for r, dz in zip(rows, correction):
        r["split"] = "train" if int(r["device"][1:3]) <= 7 else ("validation" if int(r["device"][1:3]) <= 9 else "test")
        r["cx_hybrid_pF"] = r["cx_physics_pF"] * float(np.exp(np.clip(dz, -.15, .15)))
        r["fisher_accept"] = bool(r["fisher_relative_sd"] < .05)
        for name in ["physics", "hybrid"]:
            r[f"cx_gated_{name}_pF"] = r[f"cx_{name}_pF"] if r["fisher_accept"] else r["cx_nominal_pF"]
        r.pop("feature")
        r.pop("target_residual")
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    test_rows = [r for r in rows if r["split"] == "test"]
    summary = dict(experiment="EXP-041", count=len(rows), seed=41, training=training,
                   fisher_relative_sd_range=[float(min(r["fisher_relative_sd"] for r in test_rows)),
                                             float(max(r["fisher_relative_sd"] for r in test_rows))],
                   test=summarize(rows), model_scope="same COMSOL-matrix network teacher; unseen geometry, not independent physics")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in summary["test"]:
        print(r["skew_ns"], r["method"], "P95", round(100 * r["p95"], 2),
              "median", round(100 * r["median"], 2), "accepted", r["accepted"], flush=True)


if __name__ == "__main__":
    main()
