"""Direct first-task training on existing COMSOL-matrix families and DAB replay."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "experiment57_wf3_pretrained_transfer_20261016"
sys.path.insert(0, str(PREVIOUS))
from hft_adapter_probe import ConditionedEncoder, healthy_inputs, module_from_file
from load_circuit_gnn import REVIEWED_SOURCE_SHA

NAMES = ["open_baseline", "P2_z_minus", "P2_z_plus", "S2_r_minus", "S2_r_plus",
         "reference_gap_minus", "reference_gap_plus"]
FAMILY = np.array([0, 1, 1, 2, 2, 3, 3])
SEED = 5801


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    replay_path = HERE.parent / "experiment55_wf1_comsol_dab_replay_20261016" / "run_replay.py"
    replay = module_from_file("wf3_task_dab_replay", replay_path)
    matrix_dir = HERE.parent / "experiment45_comsol_teacher_validation_20261013" / "results"
    cs = np.stack([replay.network.matrix(matrix_dir / f"{n}_dense2p5" / "C.csv") for n in NAMES])
    ls = np.stack([replay.network.matrix(matrix_dir / f"{n}_fine" / "L.csv") for n in NAMES])
    voltage, f0, window = replay.voltage_window()
    harmonics = 1 + 2 * np.rint(np.linspace(0, 35, 16)).astype(int)
    frequencies = f0 * harmonics
    v = voltage[harmonics]
    graph_inputs, _ = healthy_inputs()
    return replay.network, cs, ls, v, frequencies, graph_inputs[:3], window


def response(network, c, l, voltage, frequencies):
    radius = np.r_[np.full(4, 0.01125), np.full(4, 0.01325)]
    resistance = np.diag(2 * np.pi * radius / (5.8e7 * 0.0005 * 0.001))
    currents, potentials, displacements = [], [], []
    for frequency, v in zip(frequencies, voltage):
        jw = 2j * np.pi * frequency
        nodal = network.A @ np.linalg.solve(resistance + jw * l, network.A.T) + jw * network.D @ c @ network.D.T
        u = np.zeros(10, dtype=complex)
        u[network.PORTS] = v
        u[network.INNER] = -np.linalg.solve(nodal[np.ix_(network.INNER, network.INNER)],
                                           nodal[np.ix_(network.INNER, network.PORTS)] @ v)
        phi = network.D.T @ u
        currents.append((nodal @ u)[network.PORTS])
        potentials.append(phi)
        displacements.append(jw * c @ phi)
    result = tuple(np.asarray(a) for a in (currents, potentials, displacements))
    assert all(np.isfinite(a).all() for a in result)
    return result


def generate(network, cs, ls, voltage, frequencies):
    baseline = response(network, cs[0], ls[0], voltage, frequencies)
    sensor = 1 / (1 + 1j * frequencies[:, None] / 50e6)
    rows, raw, classes, amplitudes, splits = [], [], [], [], []
    for split, counts, seed in ((0, (80, 72), 58010), (1, (20, 18), 58020), (2, (40, 36), 58030)):
        rng = np.random.default_rng(seed)
        for kind in range(7):
            for _ in range(counts[0] if kind == 0 else counts[1]):
                alpha = 0.0 if kind == 0 else float(rng.uniform(0.15, 1.0))
                c = cs[0] + alpha * (cs[kind] - cs[0])
                l = ls[0] + alpha * (ls[kind] - ls[0])
                current = response(network, c, l, voltage, frequencies)[0]
                noise = 1e-5 * (rng.normal(size=current.shape) + 1j * rng.normal(size=current.shape))
                residual = sensor * (current - baseline[0]) + noise
                observation = np.column_stack((voltage / 500.0, residual / 50.0))
                raw.append(np.r_[observation.real.ravel(), observation.imag.ravel()])
                classes.append(kind); amplitudes.append(alpha); splits.append(split)
        print("DATA_SPLIT", split, "total", len(raw), flush=True)
    raw = np.asarray(raw, dtype=np.float32)
    split = np.asarray(splits)
    mean = raw[split == 0].mean(0)
    std = raw[split == 0].std(0)
    std = np.where(std > 1e-10, std, 1.0)
    x = (raw - mean) / std
    assert np.isfinite(x).all() and x.shape[1] == 128
    np.savez_compressed(HERE / "dataset.npz", x=x, raw=raw, label=np.asarray(classes),
                        amplitude=np.asarray(amplitudes, dtype=np.float32), split=split, mean=mean, std=std)
    np.savez_compressed(HERE / "teacher_states.npz", C=cs, L=ls, voltage=voltage, frequencies=frequencies)
    return x, np.asarray(classes), np.asarray(amplitudes, dtype=np.float32), split, mean, std, baseline


class TaskModel(nn.Module):
    def __init__(self, graph):
        super().__init__()
        meta = json.loads((PREVIOUS / "circuit_gnn_load_receipt.json").read_text(encoding="utf-8"))
        source = PREVIOUS / "sources_circuit_gnn" / "model.py"
        assert sha(source) == REVIEWED_SOURCE_SHA
        author = module_from_file("reviewed_author_task_model", source)
        backbone = author.GIN(n_node_attr=meta["node_features"], n_node_code=meta["hidden"],
                              n_edge_attr=meta["edge_features"], n_edge_code=meta["hidden"],
                              n_layers=meta["layers"], dropout=0, use_gpu=False)
        backbone.load_state_dict(torch.load(PREVIOUS / "pretrained_circuit_encoder.pt",
                                            map_location="cpu", weights_only=True), strict=True)
        self.encoder = ConditionedEncoder(backbone, meta["node_features"], meta["edge_features"])
        self.head = nn.Sequential(nn.LayerNorm(1200), nn.Linear(1200, 128), nn.SiLU(), nn.Linear(128, 8))
        for name, value in zip(("node", "edge", "adjacency"), graph):
            self.register_buffer(name, value)

    def forward(self, wave):
        batch = wave.shape[0]
        h = self.encoder(self.node.expand(batch, -1, -1), self.edge.expand(batch, -1, -1, -1),
                         self.adjacency.expand(batch, -1, -1), wave)
        # Known candidate dictionary: P2, S2 and the global reference-gap direction.
        pooled = torch.cat((h.mean(1), h[:, 1], h[:, 5]), -1)
        result = self.head(pooled)
        return result[:, :7], torch.sigmoid(result[:, 7])


def objective(model, x, label, amplitude):
    logits, prediction = model(x)
    return F.cross_entropy(logits, label) + 4 * F.mse_loss(prediction, amplitude)


def train(x, label, amplitude, split, graph):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TaskModel(graph).to(device)
    x = torch.tensor(x, device=device)
    label = torch.tensor(label, dtype=torch.long, device=device)
    amplitude = torch.tensor(amplitude, device=device)
    train_ids = torch.tensor(np.flatnonzero(split == 0), device=device)
    valid_ids = torch.tensor(np.flatnonzero(split == 1), device=device)
    backbone = list(model.encoder.backbone.parameters())
    backbone_ids = {id(p) for p in backbone}
    new_parameters = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 1e-5},
                                  {"params": new_parameters, "lr": 1e-3}], weight_decay=1e-5)
    model.encoder.backbone.requires_grad_(False)
    start = time.monotonic()
    best, best_epoch, stale, history, best_state = float("inf"), -1, 0, [], None
    stop_reason = "epoch_limit"
    for epoch in range(100):
        if epoch == 10:
            model.encoder.backbone.requires_grad_(True)
            print("UNFREEZE_BACKBONE", flush=True)
        model.train()
        values = []
        for ids in train_ids[torch.randperm(len(train_ids), device=device)].split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, x[ids], label[ids], amplitude[ids])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("nonfinite task loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            values.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation = float(objective(model, x[valid_ids], label[valid_ids], amplitude[valid_ids]))
            logits, pred_alpha = model(x[valid_ids])
            accuracy = float((logits.argmax(-1) == label[valid_ids]).float().mean())
        row = {"epoch": epoch, "train_loss": float(np.mean(values)), "validation_loss": validation,
               "validation_accuracy": accuracy, "elapsed_s": time.monotonic() - start}
        history.append(row)
        with (HERE / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        if validation < best - 1e-5:
            best, best_epoch, stale = validation, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, HERE / "best_model.pt")
        else:
            stale += 1
        if epoch % 5 == 0:
            print(json.dumps(row), flush=True)
        if stale >= 20 and epoch >= 20:
            stop_reason = "validation_early_stop"; break
        if time.monotonic() - start >= 600:
            stop_reason = "training_time_limit"; break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"device": device, "torch": torch.__version__, "seed": SEED,
                   "epochs_completed": len(history), "best_epoch": best_epoch, "best_validation_loss": best,
                   "training_seconds": time.monotonic() - start, "stop_reason": stop_reason}


def evaluate(model, x, label, amplitude, network, cs, ls, voltage, frequencies, baseline):
    device = next(model.parameters()).device
    with torch.no_grad():
        logits, alpha = model(torch.tensor(x, device=device))
        probability = logits.softmax(-1).cpu().numpy()
        predicted = probability.argmax(1)
        alpha = alpha.cpu().numpy()
    rows = []
    for k, (truth, amount, guess, guessed_amount) in enumerate(zip(label, amplitude, predicted, alpha)):
        true = response(network, cs[0] + amount * (cs[truth] - cs[0]),
                        ls[0] + amount * (ls[truth] - ls[0]), voltage, frequencies)
        estimate = response(network, cs[0] + guessed_amount * (cs[guess] - cs[0]),
                            ls[0] + guessed_amount * (ls[guess] - ls[0]), voltage, frequencies)
        target_vector, guessed_vector = np.zeros(6), np.zeros(6)
        if truth: target_vector[truth - 1] = amount
        if guess: guessed_vector[guess - 1] = guessed_amount
        row = {"sample": k, "true_class": int(truth), "predicted_class": int(guess),
               "alpha": float(amount), "predicted_alpha": float(guessed_amount),
               "confidence": float(probability[k].max()), "correct": bool(truth == guess),
               "coordinate_l2": float(np.linalg.norm(target_vector - guessed_vector)),
               "healthy_coordinate_l2": float(np.linalg.norm(target_vector))}
        for task, slot in (("turn_voltage", 1), ("net_displacement", 2)):
            denominator = max(np.linalg.norm(true[slot]), 1e-30)
            row[f"{task}_nrmse"] = float(np.linalg.norm(estimate[slot] - true[slot]) / denominator)
            row[f"healthy_{task}_nrmse"] = float(np.linalg.norm(baseline[slot] - true[slot]) / denominator)
        rows.append(row)
    changed = label != 0
    healthy = ~changed
    confidence = probability.max(1)
    summary = {"samples": len(label), "seven_class_accuracy": float(np.mean(predicted == label)),
               "family_accuracy": float(np.mean(FAMILY[predicted] == FAMILY[label])),
               "healthy_false_update_rate": float(np.mean(predicted[healthy] != 0)) if healthy.any() else None,
               "acceptance_at_0p7": float(np.mean(confidence >= 0.7)),
               "accepted_accuracy": float(np.mean(predicted[confidence >= .7] == label[confidence >= .7])) if np.any(confidence >= .7) else None,
               "confusion": np.zeros((7, 7), dtype=int).tolist()}
    confusion = np.zeros((7, 7), dtype=int)
    for a, b in zip(label, predicted): confusion[a, b] += 1
    summary["confusion"] = confusion.tolist()
    for key in ("coordinate_l2", "healthy_coordinate_l2", "turn_voltage_nrmse", "healthy_turn_voltage_nrmse",
                "net_displacement_nrmse", "healthy_net_displacement_nrmse"):
        values = np.array([r[key] for r in rows])[changed]
        summary[key] = {"mean": float(values.mean()), "p95": float(np.quantile(values, .95))}
    return rows, summary


def main():
    start = time.monotonic()
    print("START_DIRECT_HFT_TASK", flush=True)
    network, cs, ls, voltage, frequencies, graph, window = setup()
    x, label, amplitude, split, mean, std, baseline = generate(network, cs, ls, voltage, frequencies)
    print("TRAIN_PRETRAINED_TASK", flush=True)
    model, training = train(x, label, amplitude, split, graph)
    test = split == 2
    rows, scores = evaluate(model, x[test], label[test], amplitude[test], network, cs, ls, voltage, frequencies, baseline)
    sensor = 1 / (1 + 1j * frequencies[:, None] / 50e6)
    endpoint_features = []
    for kind in range(7):
        current = response(network, cs[kind], ls[kind], voltage, frequencies)[0]
        observation = np.column_stack((voltage / 500, sensor * (current - baseline[0]) / 50))
        endpoint_features.append(np.r_[observation.real.ravel(), observation.imag.ravel()])
    endpoint_features = (np.asarray(endpoint_features, dtype=np.float32) - mean) / std
    endpoint_rows, endpoint_scores = evaluate(model, endpoint_features, np.arange(7), np.r_[0., np.ones(6)],
                                             network, cs, ls, voltage, frequencies, baseline)
    for filename, records in (("test_cases.csv", rows), ("endpoint_cases.csv", endpoint_rows)):
        with (HERE / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summary = {"status": "direct_pretrained_task_training_completed", "training": training,
               "source_encoder_sha256": sha(PREVIOUS / "pretrained_circuit_encoder.pt"),
               "script_sha256": sha(__file__), "classes": NAMES, "dab_window": window,
               "frequencies_Hz": frequencies.tolist(), "test": scores, "original_endpoints": endpoint_scores,
               "total_seconds": time.monotonic() - start,
               "scope": "single-seed known seven-teacher convex matrix family; new amplitude/noise only, not unseen geometry or full turn localization",
               "not_claimed": ["pretraining superiority", "hardware validity", "closed-loop DAB", "physical intermediate displacements"]}
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
