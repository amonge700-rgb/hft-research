"""One frozen WF1 comparison: full-network teacher, conditional EIG, physical LS, CNN.

shortcut: R/L are fixed at their available COMSOL frequency; upgrade after
independently solved frequency-dependent magnetic matrices and hardware data.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
EXP = ROOT.parents[1]
EXP45 = EXP / "experiment45_comsol_teacher_validation_20261013" / "results"
EXP49 = EXP / "experiment49_wf1_distributed_to_pi_20261015" / "run.py"
EXP55 = EXP / "experiment55_wf1_comsol_dab_replay_20261016"
LAB31 = ROOT.parent / "LAB31_IW56_DAB_LINK_20261020" / "replay_56turn_ports.py"
TRAIN = ("open_baseline", "P2_z_minus", "P2_z_plus", "S2_r_minus", "S2_r_plus")
VALID = "reference_gap_minus"
TEST = ("reference_gap_plus", "lab_IW56")
K = 20
FIT_MAX = 5e6
F_MAX = 10e6
NOISE_A = 2e-6  # Synthetic FFT-coefficient noise per real component; not instrument calibration.
SEED = 20261020


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


small = load_module(EXP49, "wf1_small_network")
large = load_module(LAB31, "wf1_large_network")


def design(v: np.ndarray, frequency: float) -> np.ndarray:
    v1, v2 = v
    return 1j * 2*np.pi*frequency*1e-12*np.array(
        [[v1, 0, v1-v2], [0, v2, v2-v1]], dtype=complex)


def real_rows(z: np.ndarray) -> np.ndarray:
    return np.concatenate((z.real.reshape(-1, z.shape[-1]), z.imag.reshape(-1, z.shape[-1])), axis=0)


def current_channels(z: np.ndarray) -> np.ndarray:
    return np.stack((z[:, 0].real, z[:, 1].real, z[:, 0].imag, z[:, 1].imag))


def make_data():
    _, _, vf, f0 = large.voltage_window()
    count = min(int(F_MAX/f0), len(vf)-1)
    frequencies = np.arange(1, count+1)*f0
    x = np.stack([design(vf[h], frequencies[h-1]) for h in range(1, count+1)])
    manifest = json.loads((EXP45 / "verified_dense_manifest.json").read_text(encoding="utf-8"))
    labels = {d["label"] for d in manifest["teachers"]}
    assert manifest["complete"] and set(TRAIN+(VALID,)+TEST[:1]).issubset(labels)
    result = {}
    for name in TRAIN+(VALID,)+TEST[:1]:
        c = small.matrix(EXP45 / f"{name}_dense2p5" / "C.csv")
        l = small.matrix(EXP45 / f"{name}_fine" / "L.csv")
        zero = np.zeros_like(c)
        y100 = small.port_admittance(c, l, 100e3)
        ym100 = small.port_admittance(zero, l, 100e3)
        y = np.stack([(small.port_admittance(c, l, f)-small.port_admittance(zero, l, f)) @ vf[h]
                      for h, f in enumerate(frequencies, start=1)])
        result[name] = {"truth": reference(y100-ym100), "current": y}
    l, r, c, a = large.matrices()
    zero = np.zeros_like(c)
    y100 = large.admittance(l, r, c, a, 100e3)
    ym100 = large.admittance(l, r, zero, a, 100e3)
    y = np.stack([(large.admittance(l, r, c, a, f)-large.admittance(l, r, zero, a, f)) @ vf[h]
                  for h, f in enumerate(frequencies, start=1)])
    result["lab_IW56"] = {"truth": reference(y100-ym100), "current": y}
    return result, x, frequencies, f0


def reference(delta_y: np.ndarray) -> np.ndarray:
    cm = delta_y.imag/(2*np.pi*100e3)*1e12
    cps = -cm[0, 1]
    return np.array([cm[0, 0]-cps, cm[1, 1]-cps, cps])


def ls(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    matrix = real_rows(x[idx])
    target = np.r_[y[idx].real.ravel(), y[idx].imag.ravel()]
    return np.linalg.lstsq(matrix, target, rcond=None)[0]


def eig_order(data: dict, x: np.ndarray, fit_idx: np.ndarray):
    theta = np.stack([data[n]["truth"] for n in TRAIN])
    prior = np.cov(theta, rowvar=False) + np.diag((0.01*np.mean(theta, axis=0))**2)
    residual = np.stack([data[n]["current"]-np.einsum("hij,j->hi", x, data[n]["truth"])
                         for n in TRAIN])
    precision = np.linalg.inv(prior)
    remaining = list(fit_idx)
    selected = []
    for _ in range(K):
        posterior = np.linalg.inv(precision)
        best = None
        for h in remaining:
            j = np.r_[x[h].real, x[h].imag]
            rh = np.column_stack((residual[:, h, 0].real, residual[:, h, 1].real,
                                  residual[:, h, 0].imag, residual[:, h, 1].imag))
            covariance = np.cov(rh, rowvar=False) + NOISE_A**2*np.eye(4)
            information = j.T @ np.linalg.solve(covariance, j)
            sign, logdet = np.linalg.slogdet(np.eye(3)+posterior@information)
            score = logdet/2 if sign > 0 else -np.inf
            if best is None or score > best[0]:
                best = (score, h, information)
        assert best is not None and np.isfinite(best[0])
        selected.append(best[1])
        precision += best[2]
        remaining.remove(best[1])
    return np.array(sorted(selected)), float(np.linalg.slogdet(prior)[1]-np.linalg.slogdet(np.linalg.inv(precision))[1]) / 2


class MultiScaleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(4, 12, k, padding=k//2) for k in (3, 7, 11)])
        self.mix = nn.Conv1d(36, 16, 3, padding=1)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        z = torch.cat([torch.relu(branch(x)) for branch in self.branches], dim=1)
        return self.head(torch.relu(self.mix(z)).mean(dim=-1))


def train_network(kind: str, data: dict, x: np.ndarray, idx: np.ndarray, center: np.ndarray, scale: np.ndarray):
    torch.manual_seed(SEED + (kind == "hybrid"))
    generator = np.random.default_rng(SEED + (kind == "hybrid"))
    def samples(names, repeats):
        features, targets = [], []
        for name in names:
            truth, clean = data[name]["truth"], data[name]["current"]
            for _ in range(repeats):
                noise = generator.normal(0, NOISE_A, clean.shape) + 1j*generator.normal(0, NOISE_A, clean.shape)
                noisy = clean + noise
                features.append((current_channels(noisy[idx])-center)/scale)
                base = np.clip(ls(x, noisy, idx), 1e-3, None) if kind == "hybrid" else np.ones(3)
                targets.append(np.log(truth/base))
        return torch.tensor(np.stack(features), dtype=torch.float32), torch.tensor(np.stack(targets), dtype=torch.float32)
    tx, ty = samples(TRAIN, 64)
    vx, vy = samples((VALID,), 32)
    model = MultiScaleCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best, stale, best_epoch = np.inf, 0, 0
    for epoch in range(200):
        model.train()
        for batch in torch.randperm(len(tx)).split(32):
            optimizer.zero_grad()
            loss = ((model(tx[batch])-ty[batch])**2).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(((model(vx)-vy)**2).mean())
        if val < best - 1e-7:
            best, stale, best_epoch = val, 0, epoch+1
            torch.save(model.state_dict(), ROOT/f"{kind}_cnn.pt")
        else:
            stale += 1
            if stale >= 30:
                break
    model.load_state_dict(torch.load(ROOT/f"{kind}_cnn.pt", map_location="cpu", weights_only=True))
    return model.eval(), {"best_epoch": best_epoch, "validation_log_mse": best, "train_devices": len(TRAIN), "training_noise_replicates_per_device": 64}


def predict(model, kind, x, y, idx, center, scale):
    feature = torch.tensor(((current_channels(y[idx])-center)/scale)[None], dtype=torch.float32)
    with torch.no_grad():
        log_correction = model(feature).numpy()[0]
    if not np.all(np.isfinite(log_correction)) or np.any(log_correction >= np.log(np.finfo(np.float32).max)):
        return None  # Reject numerical overflow; do not clip a failed OOD estimate into a plausible value.
    correction = np.exp(log_correction)
    return correction * (np.clip(ls(x, y, idx), 1e-3, None) if kind == "hybrid" else 1)


def main():
    np.random.seed(SEED)
    torch.set_num_threads(2)
    data, x, freq, f0 = make_data()
    fit = np.flatnonzero(freq <= FIT_MAX)
    eig, eig_total = eig_order(data, x, fit)
    low = fit[:K]
    train_feature = np.stack([current_channels(data[n]["current"][eig]) for n in TRAIN])
    center = train_feature.mean(axis=(0, 2), keepdims=True).reshape(4, 1)
    scale = train_feature.std(axis=(0, 2), keepdims=True).reshape(4, 1)
    scale = np.maximum(scale, NOISE_A)
    models = {}
    training = {}
    for kind in ("direct", "hybrid"):
        models[kind], training[kind] = train_network(kind, data, x, eig, center, scale)
    prior = np.stack([data[n]["truth"] for n in TRAIN]).mean(axis=0)
    rows = []
    for name in (VALID,)+TEST:
        truth, y = data[name]["truth"], data[name]["current"]
        methods = {"prior_only": prior, "physical_all": ls(x, y, fit),
                   "physical_low20": ls(x, y, low), "physical_eig20": ls(x, y, eig),
                   "cnn_eig20": predict(models["direct"], "direct", x, y, eig, center, scale),
                   "hybrid_eig20": predict(models["hybrid"], "hybrid", x, y, eig, center, scale)}
        for method, estimate in methods.items():
            hold = freq > FIT_MAX
            if estimate is None:
                rows.append({"device": name, "role": "validation" if name==VALID else "test",
                             "method": method, "truth_pF": truth.tolist(), "estimate_pF": None,
                             "relative_errors": None, "max_relative_error": None,
                             "heldout_current_relative_error": None,
                             "negative_capacitance": None, "numerical_reject": True})
                continue
            forecast = np.einsum("hij,j->hi", x[hold], estimate)
            error = np.abs(estimate-truth)/truth
            rows.append({"device": name, "role": "validation" if name==VALID else "test",
                         "method": method, "truth_pF": truth.tolist(), "estimate_pF": estimate.tolist(),
                         "relative_errors": error.tolist(), "max_relative_error": float(error.max()),
                         "heldout_current_relative_error": float(np.linalg.norm(y[hold]-forecast)/np.linalg.norm(y[hold])),
                         "negative_capacitance": bool(np.any(estimate < 0)), "numerical_reject": False})
    output = {"status": "completed_internal_numerical_comparison", "seed": SEED,
              "same_archived_DAB_voltage_cycle": True, "one_way_replay_only": True,
              "exact_magnetic_background_given": True, "noise_sigma_complex_component_A": NOISE_A,
              "frequency_Hz": f0, "fit_harmonics": len(fit), "heldout_harmonics": int((freq>FIT_MAX).sum()),
              "eig_harmonics": (eig+1).tolist(), "eig_frequencies_Hz": freq[eig].tolist(),
              "low_harmonics": (low+1).tolist(), "eig_gaussian_information_nats": eig_total,
              "design_rank_eig": int(np.linalg.matrix_rank(real_rows(x[eig]))),
              "training": training, "rows": rows,
              "limits": ["Only seven 4+4 COMSOL geometries and one 56-turn model",
                         "100-kHz reference is same-network numerical projection, not independent truth",
                         "56-turn R/L held constant from 100 kHz through 10 MHz",
                         "No closed-loop DAB current feedback or calibrated sensor data"]}
    (ROOT/"results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("WF1_LAB32_COMPLETE", json.dumps({"eig_harmonics": (eig+1).tolist(),
          "training": training, "test": [r for r in rows if r["role"]=="test"]}))


if __name__ == "__main__":
    main()
