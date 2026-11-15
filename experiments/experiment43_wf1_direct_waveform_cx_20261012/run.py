"""Direct waveform-to-Cx estimator; one frozen architecture and geometry split."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e41 = load_module("exp41", ROOT.parent / "experiment41_wf1_cx_neural_20261012" / "run.py")
e42 = load_module("exp42", ROOT.parent / "experiment42_wf1_cx_mismatch_20261012" / "run.py")
e34 = e41.exp
torch.set_num_threads(1)
torch.manual_seed(43)
np.random.seed(43)


def sample(dev, skew, seed, basis, scenario="matched"):
    v, _, j, scale, _ = basis
    rng = np.random.default_rng(410000 + seed + (10000 if skew else 0) + 100 * int(dev["name"][1:3]))
    truth = np.log(np.r_[rng.uniform(.8, 1.2, 3), rng.uniform(.9, 1.1), rng.uniform(.97, 1.03)])
    red = e34.distribution(dev, np.random.default_rng(420000 + seed + 100 * int(dev["name"][1:3]))) if scenario == "redistribution" else None
    raw = e34.response(dev, truth, v, red)
    y = e42.mismatched_sensor(raw) if scenario == "sensor_35MHz_1ns" else e34.sensor(raw)
    vm = v * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, .0002 / 8, v.shape)
    ym = y * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, e34.NOISE[:, None], y.shape)
    nominal = e34.sensor(e34.response(dev, np.zeros(5), vm))
    residual = e34.features(ym, "edge_time_all") - e34.features(nominal, "edge_time_all")
    n = residual.size
    width = len(e34.OFFSETS)
    # shortcut: fixed EXP-041 noise whitening and event windows; replace with measured transfer functions for hardware.
    observed = (residual * np.sqrt(n) / scale[2]).reshape(8, width)
    templates = [(j[:, k] * np.sqrt(n) / scale[k]).reshape(8, width) for k in range(5)]
    waveform = np.concatenate([observed, *templates]).astype(np.float32)
    geometry = np.log(scale / scale[2]).astype(np.float32)
    nominal_cx = e34.totals(dev, np.zeros(5))[2]
    return dict(device=dev["name"], skew_ns="20/30" if skew else "0/0", seed=seed,
                scenario=scenario, cx_true_pF=nominal_cx * np.exp(truth[2]),
                cx_nominal_pF=nominal_cx, target=float(truth[2]),
                waveform=waveform, geometry=geometry)


class DirectNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trace = nn.Sequential(nn.Conv1d(48, 16, 7, padding=3), nn.Tanh(),
                                   nn.Conv1d(16, 16, 7, padding=3, groups=16), nn.Tanh(),
                                   nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 + 5, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, waveform, geometry):
        return self.head(torch.cat([self.trace(waveform), geometry], dim=1)).squeeze(1)


def train(rows):
    train_rows = [r for r in rows if r["scenario"] == "matched" and int(r["device"][1:3]) <= 7]
    val_rows = [r for r in rows if r["scenario"] == "matched" and 8 <= int(r["device"][1:3]) <= 9]
    assert len(train_rows) == 256 and len(val_rows) == 64
    aux = np.array([r["geometry"] for r in train_rows])
    mean, sd = aux.mean(0), np.maximum(aux.std(0), 1e-5)

    def tensorize(rr):
        x = torch.from_numpy(np.stack([r["waveform"] for r in rr]))
        g = torch.from_numpy((np.stack([r["geometry"] for r in rr]) - mean) / sd)
        y = torch.tensor([r["target"] for r in rr], dtype=torch.float32)
        return x, g, y

    xt, gt, yt = tensorize(train_rows)
    xv, gv, yv = tensorize(val_rows)
    net = DirectNet()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.02)
    best, best_epoch, state, stale = float("inf"), -1, None, 0
    generator = torch.Generator().manual_seed(43)
    for epoch in range(400):
        net.train()
        for ids in torch.randperm(len(xt), generator=generator).split(32):
            opt.zero_grad()
            loss = ((net(xt[ids], gt[ids]) - yt[ids]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            validation = ((net(xv, gv) - yv) ** 2).mean().item()
        if validation < best - 1e-7:
            best, best_epoch, stale = validation, epoch, 0
            state = {key: value.detach().clone() for key, value in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 40:
                break
    assert state is not None
    net.load_state_dict(state)
    net.eval()
    return net, mean, sd, dict(best_epoch=best_epoch, validation_mse=best,
                               trained_epochs=epoch + 1, parameters=sum(p.numel() for p in net.parameters()),
                               train_n=len(train_rows), validation_n=len(val_rows))


def old_rows(path):
    with path.open(encoding="utf-8") as f:
        return {(r["device"], r["skew_ns"], int(r["seed"]), r.get("scenario", "matched")): r
                for r in csv.DictReader(f)}


def summarize(rows):
    result = []
    for scenario in ["matched", "redistribution", "sensor_35MHz_1ns"]:
        for skew in ["20/30", "0/0"]:
            rr = [r for r in rows if r["scenario"] == scenario and r["skew_ns"] == skew]
            assert len(rr) == 32
            for method in ["physics", "direct"]:
                error = np.array([abs(r[f"cx_{method}_pF"] - r["cx_true_pF"]) / r["cx_true_pF"] for r in rr])
                result.append(dict(scenario=scenario, skew_ns=skew, method=method, n=len(rr),
                                   median=float(np.median(error)), p95=float(np.quantile(error, .95)),
                                   maximum=float(error.max()), big_error=int((error > .10).sum())))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    with (e34.DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        names = [r["sample_id"] for r in csv.DictReader(f)]
    assert len(names) == 12
    rows = []
    for idx, name in enumerate(names):
        dev = e34.load_device(name)
        for skew in [True, False]:
            basis = e41.physics_basis(dev, skew)
            for seed in range(16):
                rows.append(sample(dev, skew, seed, basis))
                if idx >= 10:
                    for scenario in ["redistribution", "sensor_35MHz_1ns"]:
                        rows.append(sample(dev, skew, seed, basis, scenario))
        print(f"generated {idx + 1}/12 {name}", flush=True)
    net, mean, sd, training = train(rows)
    prior = old_rows(ROOT.parent / "experiment41_wf1_cx_neural_20261012" / "results" / "trials.csv")
    prior.update(old_rows(ROOT.parent / "experiment42_wf1_cx_mismatch_20261012" / "results" / "trials.csv"))
    test = []
    replay_diff = 0.0
    for r in rows:
        if int(r["device"][1:3]) < 10:
            continue
        key = (r["device"], r["skew_ns"], r["seed"], r["scenario"])
        old = prior[key]
        replay_diff = max(replay_diff, abs(r["cx_true_pF"] - float(old["cx_true_pF"])))
        x = torch.from_numpy(r["waveform"][None])
        g = torch.from_numpy(((r["geometry"] - mean) / sd)[None])
        with torch.no_grad():
            log_ratio = float(net(x, g).item())
        test.append(dict(device=r["device"], skew_ns=r["skew_ns"], seed=r["seed"],
                         scenario=r["scenario"], cx_true_pF=r["cx_true_pF"],
                         cx_nominal_pF=r["cx_nominal_pF"],
                         cx_physics_pF=float(old["cx_physics_pF"]),
                         cx_direct_pF=float(r["cx_nominal_pF"] * np.exp(np.clip(log_ratio, -.5, .5)))))
    assert replay_diff < 1e-6, replay_diff
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=test[0].keys())
        writer.writeheader()
        writer.writerows(test)
    metrics = summarize(test)
    by_key = {(m["scenario"], m["skew_ns"], m["method"]): m for m in metrics}
    matched_pass = all(by_key[("matched", skew, "direct")]["p95"] <= .05 for skew in ["20/30", "0/0"])
    improvement = all(by_key[(scenario, skew, "direct")]["p95"] <= by_key[(scenario, skew, "physics")]["p95"]
                      and by_key[(scenario, skew, "direct")]["big_error"] <= by_key[(scenario, skew, "physics")]["big_error"]
                      and (scenario != "matched" or by_key[(scenario, skew, "direct")]["median"] <= by_key[(scenario, skew, "physics")]["median"])
                      for scenario in ["matched", "redistribution", "sensor_35MHz_1ns"] for skew in ["20/30", "0/0"])
    result = dict(experiment="EXP-043", n_test=len(test), replay_truth_max_difference_pF=replay_diff,
                  training=training, matched_pass=matched_pass, robust_improvement=improvement,
                  metrics=metrics, scope="same COMSOL 4+4 matrix teacher; no measured PWM or independent Cx reference")
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for m in metrics:
        print(m["scenario"], m["skew_ns"], m["method"], "P95", round(m["p95"] * 100, 2),
              "median", round(m["median"] * 100, 2), ">10%", m["big_error"], flush=True)
    print("matched_pass", matched_pass, "robust_improvement", improvement, flush=True)


if __name__ == "__main__":
    main()
