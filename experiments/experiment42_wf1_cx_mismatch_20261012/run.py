"""Frozen EXP-041 estimator under Cx-preserving topology and sensor mismatch."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "experiment41_wf1_cx_neural_20261012" / "run.py"
spec = importlib.util.spec_from_file_location("exp41", SOURCE)
e41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e41)
e34 = e41.exp
OUT = ROOT / "results"


def mismatched_sensor(x):
    h = np.exp(-2j * np.pi * e34.F * 1e-9) / (1 + 1j * e34.F / 35e6)
    return np.fft.irfft(np.fft.rfft(x) * h, n=e34.N)


def stressed_row(dev, skew, seed, basis, scenario):
    v, _, j, scale, fisher_std = basis
    rng = np.random.default_rng(410000 + seed + (10000 if skew else 0) + 100 * int(dev["name"][1:3]))
    truth = np.log(np.r_[rng.uniform(.8, 1.2, 3), rng.uniform(.9, 1.1), rng.uniform(.97, 1.03)])
    red = e34.distribution(dev, np.random.default_rng(420000 + seed + 100 * int(dev["name"][1:3]))) if scenario == "redistribution" else None
    if red is not None:
        for group in dev["groups"]:
            assert np.isclose(np.sum(group * red), np.sum(group), rtol=1e-12)
    raw = e34.response(dev, truth, v, red)
    yt = mismatched_sensor(raw) if scenario == "sensor_35MHz_1ns" else e34.sensor(raw)
    vm = v * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, .0002 / 8, v.shape)
    ym = yt * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, e34.NOISE[:, None], yt.shape)
    baseline = e34.features(e34.sensor(e34.response(dev, np.zeros(5), vm)), "edge_time_all")
    residual = e34.features(ym, "edge_time_all") - baseline
    z = np.clip(np.linalg.lstsq(j / scale, residual, rcond=1e-9)[0] / scale, -.5, .5)
    unexplained = residual - j @ z
    score = j.T @ residual / scale
    feat = np.r_[z, score / np.sqrt(len(residual)), np.linalg.norm(unexplained) / np.sqrt(len(residual)),
                 np.log10(max(fisher_std, 1e-12)), float(skew)]
    base_cx = e34.totals(dev, np.zeros(5))[2]
    truth_cx = e34.totals(dev, truth)[2]
    return dict(device=dev["name"], skew_ns="20/30" if skew else "0/0", seed=seed,
                cx_true_pF=truth_cx, cx_nominal_pF=base_cx,
                cx_physics_pF=base_cx * np.exp(z[2]), fisher_relative_sd=fisher_std,
                heldout_residual=np.linalg.norm(unexplained) / np.sqrt(len(residual)), feature=feat)


def summary(rows):
    out = []
    for scenario in ["matched", "redistribution", "sensor_35MHz_1ns"]:
        for skew in ["20/30", "0/0"]:
            rr = [r for r in rows if r["scenario"] == scenario and r["skew_ns"] == skew]
            assert len(rr) == 32
            for method in ["physics", "hybrid"]:
                errors = np.array([abs(r[f"cx_{method}_pF"] - r["cx_true_pF"]) / r["cx_true_pF"] for r in rr])
                accept = np.array([r["fisher_accept"] for r in rr])
                out.append(dict(scenario=scenario, skew_ns=skew, method=method, n=len(rr),
                                median=float(np.median(errors)), p95=float(np.quantile(errors, .95)),
                                max=float(errors.max()), accept=int(accept.sum()),
                                false_accept=int(((errors > .10) & accept).sum()),
                                false_accept_rate=float(((errors > .10) & accept).mean()),
                                pass_contract=bool(np.quantile(errors, .95) <= .05 and
                                                   ((errors > .10) & accept).mean() <= .05)))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    with (e34.DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        names = [r["sample_id"] for r in csv.DictReader(f)]
    assert len(names) == 12
    bases = {}
    train_rows = []
    for name in names:
        dev = e34.load_device(name)
        for skew in [True, False]:
            basis = e41.physics_basis(dev, skew)
            bases[(name, skew)] = (dev, basis)
            for seed in range(e41.SEEDS):
                train_rows.append(e41.make_row(dev, skew, seed, basis))
        print("frozen training record", name, flush=True)
    corrections, training, model = e41.train_mlp(train_rows, return_model=True)
    net, mean, sd = model
    prior = {}
    with (SOURCE.parent / "results" / "trials.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                prior[(r["device"], r["skew_ns"], int(r["seed"]))] = r
    rows = []
    max_replay_difference = 0.0
    for name in names[10:]:
        for skew in [True, False]:
            dev, basis = bases[(name, skew)]
            for seed in range(e41.SEEDS):
                for scenario in ["matched", "redistribution", "sensor_35MHz_1ns"]:
                    row = e41.make_row(dev, skew, seed, basis) if scenario == "matched" else stressed_row(dev, skew, seed, basis, scenario)
                    x = torch.from_numpy(((row["feature"].astype(np.float32) - mean) / sd)[None].astype(np.float32))
                    with torch.no_grad():
                        dz = float(net(x).item())
                    row["cx_hybrid_pF"] = row["cx_physics_pF"] * float(np.exp(np.clip(dz, -.15, .15)))
                    row["fisher_accept"] = bool(row["fisher_relative_sd"] < .05)
                    row["scenario"] = scenario
                    if scenario == "matched":
                        old = prior[(name, row["skew_ns"], seed)]
                        max_replay_difference = max(max_replay_difference,
                            abs(row["cx_physics_pF"] - float(old["cx_physics_pF"])),
                            abs(row["cx_hybrid_pF"] - float(old["cx_hybrid_pF"])))
                    row.pop("feature")
                    row.pop("target_residual", None)
                    rows.append(row)
        print("stress test", name, flush=True)
    assert max_replay_difference < 1e-6, max_replay_difference
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    metrics = summary(rows)
    result = dict(experiment="EXP-042", n=len(rows), replay_max_abs_difference_pF=max_replay_difference,
                  frozen_training=training, metrics=metrics,
                  scope="prescribed stress on same COMSOL-matrix circuit, not independent physics or hardware")
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for m in metrics:
        print(m["scenario"], m["skew_ns"], m["method"], "P95", round(100*m["p95"], 2),
              "false accepts", m["false_accept"], "/", m["n"], "pass", m["pass_contract"], flush=True)


if __name__ == "__main__":
    main()
