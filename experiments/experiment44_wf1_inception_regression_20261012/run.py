"""Inception-style multiscale direct Cx regression; development benchmark only."""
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


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


e43 = import_file("e43", ROOT.parent / "experiment43_wf1_direct_waveform_cx_20261012" / "run.py")
e41, e34 = e43.e41, e43.e34
torch.manual_seed(44)
np.random.seed(44)
torch.set_num_threads(1)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample(dev, skew, seed, basis, scenario="matched"):
    row = e43.sample(dev, skew, seed, basis, scenario)
    rng = np.random.default_rng(410000 + seed + (10000 if skew else 0) + 100 * int(dev["name"][1:3]))
    rng.uniform(.8, 1.2, 3)
    rng.uniform(.9, 1.1)
    rng.uniform(.97, 1.03)
    v = basis[0]
    vm = v * (1 + rng.normal(0, .001, (4, 1))) + rng.normal(0, .0002 / 8, v.shape)
    voltage_events = (e34.events(vm).reshape(8, len(e34.OFFSETS)) / 2).astype(np.float32)
    row["waveform"] = np.concatenate([row["waveform"], voltage_events])
    assert row["waveform"].shape == (56, len(e34.OFFSETS))
    return row


class InceptionBlock(nn.Module):
    """Multi-scale convolutions plus a residual path, adapted to 1-D regression."""

    def __init__(self, channels):
        super().__init__()
        self.bottleneck = nn.Conv1d(channels, 16, 1, bias=False)
        self.branches = nn.ModuleList([nn.Conv1d(16, 16, k, padding=k // 2, bias=False)
                                       for k in (9, 19, 39)])
        self.pool_branch = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                                         nn.Conv1d(channels, 16, 1, bias=False))
        self.norm = nn.BatchNorm1d(64)
        self.shortcut = nn.Identity() if channels == 64 else nn.Conv1d(channels, 64, 1, bias=False)
        self.activation = nn.GELU()

    def forward(self, x):
        b = self.bottleneck(x)
        merged = torch.cat([conv(b) for conv in self.branches] + [self.pool_branch(x)], dim=1)
        return self.activation(self.norm(merged) + self.shortcut(x))


class InceptionRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(InceptionBlock(56), InceptionBlock(64), InceptionBlock(64))
        self.attention = nn.Conv1d(64, 1, 1)
        self.head = nn.Sequential(nn.Linear(64 * 3 + 5, 64), nn.GELU(),
                                  nn.Dropout(.1), nn.Linear(64, 1))

    def forward(self, waveform, geometry):
        encoded = self.backbone(waveform)
        weights = torch.softmax(self.attention(encoded), dim=-1)
        attended = (encoded * weights).sum(-1)
        pooled = torch.cat([attended, encoded.mean(-1), encoded.amax(-1), geometry], dim=1)
        return self.head(pooled).squeeze(1)


def train(rows):
    tr = [r for r in rows if r["scenario"] == "matched" and int(r["device"][1:3]) <= 7]
    va = [r for r in rows if r["scenario"] == "matched" and 8 <= int(r["device"][1:3]) <= 9]
    assert len(tr) == 256 and len(va) == 64
    aux = np.stack([r["geometry"] for r in tr])
    mean, sd = aux.mean(0), np.maximum(aux.std(0), 1e-5)

    def tensors(rr):
        x = torch.from_numpy(np.stack([r["waveform"] for r in rr])).to(DEVICE)
        g = torch.from_numpy((np.stack([r["geometry"] for r in rr]) - mean) / sd).to(DEVICE)
        y = torch.tensor([r["target"] for r in rr], dtype=torch.float32, device=DEVICE)
        return x, g, y

    xt, gt, yt = tensors(tr)
    xv, gv, yv = tensors(va)
    net = InceptionRegressor().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    best, best_epoch, state, stale = float("inf"), -1, None, 0
    rng = torch.Generator().manual_seed(44)
    history = []
    for epoch in range(300):
        net.train()
        for ids in torch.randperm(len(tr), generator=rng).split(32):
            opt.zero_grad()
            loss = ((net(xt[ids], gt[ids]) - yt[ids]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            train_mse = ((net(xt, gt) - yt) ** 2).mean().item()
            val_mse = ((net(xv, gv) - yv) ** 2).mean().item()
        history.append(dict(epoch=epoch, train_mse=train_mse, validation_mse=val_mse))
        if val_mse < best - 1e-7:
            best, best_epoch, stale = val_mse, epoch, 0
            state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 30:
                break
    assert state is not None
    net.load_state_dict(state)
    net.eval()
    info = dict(best_epoch=best_epoch, validation_mse=best, trained_epochs=len(history),
                parameters=sum(p.numel() for p in net.parameters()), train_n=len(tr),
                validation_n=len(va), device=str(DEVICE))
    return net, mean, sd, info, history


def summaries(rows):
    output = []
    for scenario in ["matched", "redistribution", "sensor_35MHz_1ns"]:
        for skew in ["20/30", "0/0"]:
            rr = [r for r in rows if r["scenario"] == scenario and r["skew_ns"] == skew]
            assert len(rr) == 32
            for method in ["physics", "small_cnn", "inception"]:
                error = np.array([abs(r[f"cx_{method}_pF"] - r["cx_true_pF"]) / r["cx_true_pF"] for r in rr])
                output.append(dict(scenario=scenario, skew_ns=skew, method=method, n=len(rr),
                                   median=float(np.median(error)), p95=float(np.quantile(error, .95)),
                                   maximum=float(error.max()), big_error=int((error > .10).sum())))
    return output


def main():
    OUT.mkdir(exist_ok=True)
    with (e34.DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        names = [r["sample_id"] for r in csv.DictReader(f)]
    assert len(names) == 12
    all_rows = []
    for i, name in enumerate(names):
        dev = e34.load_device(name)
        for skew in (True, False):
            basis = e41.physics_basis(dev, skew)
            for seed in range(16):
                all_rows.append(sample(dev, skew, seed, basis))
                if i >= 10:
                    for scenario in ("redistribution", "sensor_35MHz_1ns"):
                        all_rows.append(sample(dev, skew, seed, basis, scenario))
        print(f"generated {i + 1}/12 {name}", flush=True)
    net, mean, sd, training, history = train(all_rows)
    with (OUT / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    with (ROOT.parent / "experiment43_wf1_direct_waveform_cx_20261012" / "results" / "trials.csv").open(encoding="utf-8") as f:
        old = {(r["device"], r["skew_ns"], int(r["seed"]), r["scenario"]): r
               for r in csv.DictReader(f)}
    tests = []
    replay = 0.0
    for r in all_rows:
        if int(r["device"][1:3]) < 10:
            continue
        prior = old[(r["device"], r["skew_ns"], r["seed"], r["scenario"])]
        replay = max(replay, abs(r["cx_true_pF"] - float(prior["cx_true_pF"])))
        x = torch.from_numpy(r["waveform"][None]).to(DEVICE)
        g = torch.from_numpy(((r["geometry"] - mean) / sd)[None]).to(DEVICE)
        with torch.no_grad():
            estimate = float(net(x, g).item())
        tests.append(dict(device=r["device"], skew_ns=r["skew_ns"], seed=r["seed"],
                          scenario=r["scenario"], cx_true_pF=r["cx_true_pF"],
                          cx_physics_pF=float(prior["cx_physics_pF"]),
                          cx_small_cnn_pF=float(prior["cx_direct_pF"]),
                          cx_inception_pF=float(r["cx_nominal_pF"] * np.exp(np.clip(estimate, -.5, .5)))))
    assert replay < 1e-6, replay
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tests[0].keys())
        writer.writeheader()
        writer.writerows(tests)
    metrics = summaries(tests)
    result = dict(experiment="EXP-044", status="development, no new blind geometry",
                  training=training, replay_truth_max_difference_pF=replay,
                  metrics=metrics, n_test=len(tests))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for metric in metrics:
        print(metric["scenario"], metric["skew_ns"], metric["method"],
              "P95", round(metric["p95"] * 100, 2), "median", round(metric["median"] * 100, 2),
              ">10%", metric["big_error"], flush=True)
    print("train", training, flush=True)


if __name__ == "__main__":
    main()
