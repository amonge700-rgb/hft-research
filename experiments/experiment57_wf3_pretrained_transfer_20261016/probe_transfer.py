"""Audit author sources and an optional checkpoint without executing third-party code."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = "kouroshHakha/circuit-fewshot-code"
FOLDER = "https://drive.google.com/drive/folders/1c0cskzFIPpS5qNcb9gfd5eUSfEk7f8fn"
FILES = ["README.md", "LICENSE", "requirements.txt", "cgl/models/gnn.py",
         "cgl/models/base.py", "cgl/data/graph_data.py", "cgl/utils/torch.py",
         "configs/opamp/dc/deep_gen_net/15-layer/config.py"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_url(url: str, cap: int = 4 * 1024 * 1024) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "HFT-WF3-source-audit/1.0"})
    with urllib.request.urlopen(request, timeout=12) as response:
        data = response.read(cap + 1)
    if len(data) > cap:
        raise ValueError("response exceeds explicit size cap")
    return data


def inspect_checkpoint(path: Path) -> dict:
    import torch
    if path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("checkpoint exceeds 128 MiB inspection budget")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    state = obj.get("state_dict", obj)
    if not isinstance(state, dict) or not state:
        raise ValueError("no nonempty state dictionary")
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("state dictionary contains non-tensor values")
    if not all(bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError("nonfinite tensor")
    return {"status": "tensor_audit_passed_not_model_loaded", "sha256": sha(path.read_bytes()),
            "tensor_count": len(state), "elements": sum(v.numel() for v in state.values()),
            "shapes": {k: list(v.shape) for k, v in state.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert sha(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in FILES)
        print("PASS: hashing and source paths; no network or external code executed", flush=True)
        return
    receipt = {"date": "2026-10-16", "repo": REPO, "checkpoint_folder": FOLDER,
               "checkpoint_loaded": False, "forward_probe_run": False, "training_run": False,
               "packages": {m: importlib.util.find_spec(m) is not None for m in
                            ("torch", "torch_geometric", "torch_scatter", "pytorch_lightning")}}
    try:
        commit = json.loads(read_url(f"https://api.github.com/repos/{REPO}/commits/master"))["sha"]
        assert re.fullmatch(r"[a-f0-9]{40}", commit)
        receipt["commit"] = commit
    except Exception as exc:
        receipt["commit_error"] = f"{type(exc).__name__}: {exc}"
        commit = "master"
    sources = HERE / "sources"
    sources.mkdir(exist_ok=True)

    def acquire(name: str) -> dict:
        url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{name}"
        result = {"name": name, "url": url}
        try:
            data = read_url(url)
            target = sources / name.replace("/", "__")
            target.write_bytes(data)  # Source download artifact, never imported/executed.
            result.update(status="downloaded_not_executed", bytes=len(data), sha256=sha(data))
        except Exception as exc:
            result.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
        print(json.dumps({"source": name, "status": result["status"]}), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipt["sources"] = list(pool.map(acquire, FILES))
    try:
        page = read_url(FOLDER)
        (sources / "checkpoint_folder.html").write_bytes(page)
        receipt["folder_access"] = {"status": "html_only_not_weights", "sha256": sha(page)}
    except Exception as exc:
        receipt["folder_access"] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    if args.checkpoint:
        try:
            receipt["checkpoint_audit"] = inspect_checkpoint(args.checkpoint)
        except Exception as exc:
            receipt["checkpoint_audit"] = {"status": "rejected_or_unavailable", "error": f"{type(exc).__name__}: {exc}"}
    receipt["status"] = "awaiting_checkpoint_and_semantic_input_adapter"
    target = HERE / "compatibility_receipt.json"
    target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"receipt": str(target), "status": receipt["status"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
