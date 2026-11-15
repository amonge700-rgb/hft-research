"""Strictly load the reviewed author's graph encoder; test interfaces, not HFT accuracy."""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
import zipfile

import torch

from probe_transfer import HERE, sha

REVIEWED_SOURCE_SHA = "f6a0ad479be2d8c8e5a0743147a18e1ffe7c45039c20f13d42a48e7cf4c6926a"


def tensor_state(obj):
    if not isinstance(obj, dict):
        raise ValueError("checkpoint must be a dictionary")
    for key in ("state_dict", "model_state_dict", "model", "net"):
        if key in obj and isinstance(obj[key], dict):
            obj = obj[key]
            break
    if not obj or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items()):
        raise ValueError("checkpoint is not a pure tensor state dictionary")
    if not all(bool(torch.isfinite(v).all()) for v in obj.values()):
        raise ValueError("nonfinite checkpoint tensor")
    return obj


def encoder_state(state):
    prefix = "gnn_encoder."
    result = {k.split(prefix, 1)[1]: v for k, v in state.items() if prefix in k}
    if not result:
        raise ValueError("no expected author graph encoder keys")
    return result


def self_test():
    assert list(tensor_state({"state_dict": {"x": torch.ones(2)}})) == ["x"]
    for bad in (None, {}, {"x": "not a tensor"}, {"x": torch.tensor(float("nan"))}):
        try:
            tensor_state(bad)
        except ValueError:
            continue
        raise AssertionError("invalid tensor state accepted")
    assert list(encoder_state({"module.gnn_encoder.x": torch.ones(1)})) == ["x"]
    safe = io.BytesIO()
    torch.save({"state_dict": {"x": torch.ones(2)}}, safe)
    safe.seek(0)
    assert torch.equal(tensor_state(torch.load(safe, weights_only=True))["x"], torch.ones(2))
    non_tensor = io.BytesIO()
    torch.save(SimpleNamespace(value="not allowed as a default checkpoint global"), non_tensor)
    non_tensor.seek(0)
    try:
        torch.load(non_tensor, weights_only=True)
    except Exception as exc:
        assert "Weights only load failed" in str(exc)
    else:
        raise AssertionError("unexpected custom global accepted by default tensor-only loader")
    print("PASS: tensor validation, prefix extraction, finite checks and restricted-load guard", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    torch.set_num_threads(4)
    acquisition = json.loads((HERE / "circuit_gnn_acquisition.json").read_text(encoding="utf-8"))
    archive_path = HERE / "circuit_gnn_example.zip"
    assert sha(archive_path.read_bytes()) == acquisition["archive"]["sha256"]
    report = {"candidate": "hehaodele/circuit-gnn", "training_run": False,
              "source_domain": "square resonator filters, not HFT winding inverse identification",
              "license_note": "local research inspection only; redistribution permission not established",
              "checkpoint_attempts": []}
    state, chosen = None, None
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [m for m in archive.infolist() if m.filename.endswith((".pth", ".pt", ".ckpt", ".pkl"))
                      and any(tag in m.filename.lower() for tag in ("model", "checkpoint", "net"))
                      and m.file_size < 128 * 1024 * 1024]
        for member in sorted(candidates, key=lambda m: m.filename, reverse=True):
            try:
                payload = archive.read(member)
                # The external checkpoint may contain executable pickle: never disable this guard.
                loaded = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                candidate_state = tensor_state(loaded)
                encoder_state(candidate_state)
                state, chosen = candidate_state, member.filename
                report["checkpoint_sha256"] = sha(payload)
                report["checkpoint_attempts"].append({"name": chosen, "status": "safe_tensor_load_passed"})
                break
            except Exception as exc:
                report["checkpoint_attempts"].append({"name": member.filename,
                                                       "status": "rejected", "error": str(exc)})
    if state is None:
        report["status"] = "no_safely_loadable_author_weight_found"
        (HERE / "circuit_gnn_load_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise RuntimeError(report["status"])
    source = HERE / "sources_circuit_gnn" / "model.py"
    assert sha(source.read_bytes()) == REVIEWED_SOURCE_SHA, "source changed after manual review"
    spec = importlib.util.spec_from_file_location("reviewed_author_circuit_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Reviewed module imports torch only; __main__ is not run.
    weights = encoder_state(state)
    hidden, node_dim = weights["node_encoder.0.weight"].shape
    layer_ids = sorted({int(m.group(1)) for k in weights if (m := re.match(r"gin_layer_(\d+)\.", k))})
    assert layer_ids == list(range(len(layer_ids))) and layer_ids
    edge_dim = weights["gin_layer_0.edge_processor.weight"].shape[1] - 2 * (hidden + node_dim)
    assert edge_dim > 0
    encoder = module.GIN(n_node_attr=node_dim, n_node_code=hidden, n_edge_attr=edge_dim,
                         n_edge_code=hidden, n_layers=len(layer_ids), use_gpu=False, dropout=0)
    encoder.load_state_dict(weights, strict=True)
    assert set(encoder.state_dict()) == set(weights)
    assert all(torch.equal(encoder.state_dict()[k], value) for k, value in weights.items())
    encoder.eval().requires_grad_(False)
    torch.manual_seed(5701)
    node = (torch.randn(2, 8, node_dim) * 0.1).requires_grad_(True)
    edge = torch.randn(2, 8, 8, edge_dim) * 0.1
    adjacency = (1 - torch.eye(8)).expand(2, -1, -1)
    output = encoder(node, edge, adjacency)
    assert output.shape == (2, 8, hidden) and bool(torch.isfinite(output).all())
    permutation = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3])
    permuted = encoder(node[:, permutation], edge[:, permutation][:, :, permutation],
                       adjacency[:, permutation][:, :, permutation])
    torch.testing.assert_close(permuted, output[:, permutation], atol=1e-4, rtol=1e-5)
    permutation_error = float(((permuted - output[:, permutation]).norm() / output.norm().clamp_min(1e-20)).detach())
    output.square().mean().backward()
    assert node.grad is not None and bool(torch.isfinite(node.grad).all()) and node.grad.norm() > 0
    assert all(p.grad is None for p in encoder.parameters())
    report.update(status="author_encoder_strict_load_and_interface_probes_passed",
                  checkpoint_member=chosen, source_sha256=REVIEWED_SOURCE_SHA,
                  node_features=node_dim, edge_features=edge_dim, hidden=hidden, layers=len(layer_ids),
                  encoder_tensor_count=len(weights), encoder_parameter_elements=sum(p.numel() for p in encoder.parameters()),
                  loaded_encoder_tensor_fraction=1.0, loaded_encoder_element_fraction=1.0,
                  reused_full_checkpoint_element_fraction=sum(v.numel() for v in weights.values()) / sum(v.numel() for v in state.values()),
                  output_shape=list(output.shape), permutation_relative_error=permutation_error,
                  frozen_encoder_input_gradient_norm=float(node.grad.norm()),
                  scope="synthetic 8-node interface tensors only; not HFT transfer benefit or localization validation",
                  next_required="HFT semantic input adapter and paired same-architecture target-task evaluation")
    torch.save(weights, HERE / "pretrained_circuit_encoder.pt")
    (HERE / "circuit_gnn_load_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
