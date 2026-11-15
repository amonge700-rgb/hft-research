"""Connect a healthy HFT graph and archived DAB replay to the frozen author encoder.

Untrained adapters are interface tests, not a physical parameter estimator.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from load_circuit_gnn import REVIEWED_SOURCE_SHA
from probe_transfer import HERE, sha


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ConditionedEncoder(nn.Module):
    """Required target-domain adapters; author graph layers stay unchanged."""
    def __init__(self, backbone, node_dim, edge_dim):
        super().__init__()
        self.backbone = backbone
        self.node_adapter = nn.Linear(5, node_dim)
        self.wave_adapter = nn.Linear(128, node_dim, bias=False)
        self.edge_adapter = nn.Linear(6, edge_dim)

    def forward(self, node, edge, adjacency, wave):
        node_in = self.node_adapter(node) + self.wave_adapter(wave)[:, None, :]
        return self.backbone(node_in, self.edge_adapter(edge), adjacency)


def healthy_inputs():
    experiments = HERE.parent
    teacher_dir = experiments / "experiment45_comsol_teacher_validation_20261013" / "results"
    manifest_path = teacher_dir / "verified_dense_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline = next(t for t in manifest["teachers"] if t["label"] == "open_baseline")
    positions = np.asarray([t["position_mm"] for t in baseline["binding"]["bindings"]])
    # Reuse the read-only archived-voltage loader and declared full-network replay, not the WF1 estimator.
    replay_path = experiments / "experiment55_wf1_comsol_dab_replay_20261016" / "run_replay.py"
    replay = module_from_file("wf3_probe_archived_dab", replay_path)
    network = replay.network
    c = network.matrix(teacher_dir / "open_baseline_dense2p5" / "C.csv")
    l = network.matrix(teacher_dir / "open_baseline_fine" / "L.csv")
    voltage, f0, window = replay.voltage_window()
    hs = np.arange(1, 17)
    current = np.stack([network.port_admittance(c, l, f0 * h) @ voltage[h] for h in hs])
    # Explicit fixed probe scales, not statistics fit to held-out labels or the source RF geometry.
    observed = np.column_stack((voltage[hs] / 500.0, current / 50.0))
    wave = np.r_[observed.real.ravel(), observed.imag.ravel()]
    mutual = -c.copy()
    np.fill_diagonal(mutual, 0)
    assert mutual.min() >= -1e-20 and c.sum(1).min() >= -1e-20
    winding = np.repeat([-1.0, 1.0], 4)
    node = np.column_stack((winding, positions[:, 0] / 20, positions[:, 1] / 5,
                            np.log1p(np.diag(l) / 1e-6), np.log1p(np.maximum(c.sum(1), 0) / 1e-11)))
    delta = positions[:, None, :] - positions[None, :, :]
    same = winding[:, None] == winding[None, :]
    series = same & (np.abs(np.arange(8)[:, None] - np.arange(8)[None, :]) == 1)
    edge = np.stack((np.log1p(np.maximum(mutual, 0) / 1e-11), np.arcsinh(l / 1e-6),
                     delta[:, :, 0] / 2, delta[:, :, 1] / 5, same.astype(float), series.astype(float)), -1)
    adjacency = 1 - np.eye(8)
    assert node.shape == (8, 5) and edge.shape == (8, 8, 6) and wave.shape == (128,)
    assert all(np.isfinite(x).all() for x in (node, edge, wave))
    inputs = [torch.tensor(x[None], dtype=torch.float32) for x in (node, edge, adjacency, wave)]
    info = {"teacher": "healthy open_baseline only", "teacher_manifest_sha256": sha(manifest_path.read_bytes()),
            "replay_loader_sha256": sha(replay_path.read_bytes()), "dab_window": window,
            "harmonics": hs.tolist(), "maximum_frequency_Hz": float(hs[-1] * f0),
            "wave_channels": ["Vp", "Vs", "Ip", "Is"],
            "current_origin": "healthy full COMSOL-matrix network response to saved DAB voltages, not sensor measurements",
            "normalization": {"voltage_V": 500, "current_A": 50, "radius_mm": 20, "axial_mm": 5,
                              "inductance_H": 1e-6, "capacitance_F": 1e-11},
            "not_used": ["perturbed C/L as encoder input", "fault labels", "internal true states", "GB-scale source dataset"]}
    return inputs, info


def main():
    torch.set_num_threads(4)
    torch.manual_seed(5702)
    loaded = json.loads((HERE / "circuit_gnn_load_receipt.json").read_text(encoding="utf-8"))
    source = HERE / "sources_circuit_gnn" / "model.py"
    assert sha(source.read_bytes()) == REVIEWED_SOURCE_SHA
    author = module_from_file("reviewed_author_hft_interface", source)
    backbone = author.GIN(n_node_attr=loaded["node_features"], n_node_code=loaded["hidden"],
                          n_edge_attr=loaded["edge_features"], n_edge_code=loaded["hidden"],
                          n_layers=loaded["layers"], dropout=0, use_gpu=False)
    weights = torch.load(HERE / "pretrained_circuit_encoder.pt", map_location="cpu", weights_only=True)
    backbone.load_state_dict(weights, strict=True)
    backbone.requires_grad_(False).eval()
    model = ConditionedEncoder(backbone, loaded["node_features"], loaded["edge_features"])
    inputs, info = healthy_inputs()
    embedded = model(*inputs)
    assert embedded.shape == (1, 8, loaded["hidden"]) and bool(torch.isfinite(embedded).all())
    embedded.square().mean().backward()
    gradients = {name: float(parameter.grad.norm()) for name, parameter in model.named_parameters()
                 if parameter.requires_grad and parameter.grad is not None}
    assert gradients and all(np.isfinite(v) and v > 0 for v in gradients.values())
    assert all(p.grad is None for p in backbone.parameters())
    assert all(torch.equal(backbone.state_dict()[key], value) for key, value in weights.items())
    report = {"status": "healthy_HFT_DAB_input_and_adapter_gradient_probe_passed", "training_run": False,
              "physical_estimator_built": False, "transfer_accuracy_evaluated": False,
              "adapter_initialized_not_trained": True, "inputs": info, "output_shape": list(embedded.shape),
              "adapter_gradient_norms": gradients, "backbone_unchanged": True,
              "trainable_adapter_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "scope": "input plumbing and differentiability only; no fault detection, localization or sample-efficiency claim"}
    (HERE / "hft_adapter_receipt.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
