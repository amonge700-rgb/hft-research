"""Download the author-linked alternative checkpoint; inspect zip, never execute it."""
import json
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

from probe_transfer import HERE, read_url, sha

REPO = "hehaodele/circuit-gnn"
URL = "https://circuit-gnn.csail.mit.edu/exp_example.zip"


def main():
    receipt = {"candidate": REPO, "checkpoint_url": URL,
               "status": "acquisition_only_not_model_loaded", "training_run": False}
    try:
        meta = json.loads(read_url(f"https://api.github.com/repos/{REPO}"))
        receipt["github_license_metadata"] = meta.get("license")
        commit = json.loads(read_url(f"https://api.github.com/repos/{REPO}/commits/master"))["sha"]
        receipt["commit"] = commit
    except Exception as exc:
        receipt["metadata_error"] = str(exc)
        commit = "master"
    source_dir = HERE / "sources_circuit_gnn"
    source_dir.mkdir(exist_ok=True)
    receipt["sources"] = []
    receipt_path = HERE / "circuit_gnn_acquisition.json"
    for name in ("README.md", "model.py", "config.py", "dataset.py", "utils.py"):
        url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{name}"
        cached = source_dir / name
        try:
            data = cached.read_bytes() if cached.exists() else read_url(url)
            cached.write_bytes(data)
            receipt["sources"].append({"name": name, "requested_url": url, "sha256": sha(data),
                                       "status": "cached_or_downloaded_content_hash_recorded"})
            print("SOURCE", name, len(data), flush=True)
        except Exception as exc:
            receipt["sources"].append({"name": name, "url": url, "error": str(exc)})
            print("SOURCE_UNAVAILABLE", name, flush=True)
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    target = HERE / "circuit_gnn_example.zip"
    if not target.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "HFT-WF3-weight-audit/1.0"})
        limit = 128 * 1024 * 1024
        with urllib.request.urlopen(request, timeout=30) as response:
            advertised = int(response.headers.get("Content-Length", "0"))
            if advertised > limit:
                raise ValueError("archive exceeds 128 MiB acquisition budget")
            chunks, count, milestone = [], 0, 0
            while True:
                data = response.read(1024 * 1024)
                if not data:
                    break
                count += len(data)
                if count > limit:
                    raise ValueError("archive exceeds explicit acquisition budget")
                chunks.append(data)
                if count // (16 * 1024 * 1024) > milestone:
                    milestone = count // (16 * 1024 * 1024)
                    print("DOWNLOAD_MIB", count // (1024 * 1024), flush=True)
            if advertised and count != advertised:
                raise ValueError("incomplete download")
        payload = b"".join(chunks)
        if payload[:4] != b"PK\x03\x04":
            raise ValueError("download is not a ZIP archive")
        target.write_bytes(payload)
    receipt["archive"] = {"path": str(target), "bytes": target.stat().st_size,
                          "sha256": sha(target.read_bytes())}
    with zipfile.ZipFile(target) as archive:
        entries = []
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in member.filename:
                raise ValueError("unsafe archive member path")
            entries.append({"name": member.filename, "bytes": member.file_size,
                            "compressed_bytes": member.compress_size})
        receipt["entries"] = entries
        if sum(member.file_size for member in archive.infolist()) > 512 * 1024 * 1024:
            raise ValueError("uncompressed archive exceeds inspection budget")
        error = archive.testzip()
        if error is not None:
            raise ValueError(f"archive CRC failure: {error}")
        receipt["zip_crc_pass"] = True
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"archive": receipt["archive"], "entries": len(receipt["entries"]),
                      "zip_crc_pass": receipt["zip_crc_pass"],
                      "checkpoints": [x for x in receipt["entries"] if x["name"].endswith((".pth", ".ckpt"))]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
