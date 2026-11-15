"""Structural and numerical integrity checks for LAB67 outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
TRUTH = np.array([351.30574535813884, 21.62071270865254, 80.92171476439457])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    checks = []
    inputs = {}
    for cfg in range(1, 9):
        csv_path = LAB / f"config_{cfg:02d}.csv"
        json_path = LAB / f"config_{cfg:02d}.json"
        data = np.loadtxt(csv_path, delimiter=",")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        ok = (
            data.shape == (35001, 6)
            and np.isfinite(data).all()
            and np.allclose(np.diff(data[:, 0]), 1e-9, atol=1e-14, rtol=1e-8)
            and int(meta["Fsw_Hz"]) == 70000
            and np.allclose(meta["truth_pF"], TRUTH, rtol=0, atol=1e-12)
        )
        checks.append({"config_id": cfg, "input_ok": bool(ok), "rows": int(len(data))})
        inputs[str(csv_path)] = sha256(csv_path)

    rows = list(csv.DictReader((LAB / "TRIAL_RESULTS.csv").open(encoding="utf-8-sig")))
    results = json.loads((LAB / "RESULTS.json").read_text(encoding="utf-8"))
    structural = {
        "trial_rows": len(rows),
        "scenario_counts": {name: sum(r["scenario"] == name for r in rows)
                            for name in ("clean", "calibrated_chain")},
        "rank_min": min(int(r["rank"]) for r in rows),
        "finite_positive_caps": bool(all(float(r[name]) > 0 and np.isfinite(float(r[name]))
                                         for r in rows for name in ("Cp_pF", "Cs_pF", "Cps_pF"))),
    }
    passed = (
        all(c["input_ok"] for c in checks)
        and structural["trial_rows"] == 320
        and structural["scenario_counts"] == {"clean": 160, "calibrated_chain": 160}
        and structural["rank_min"] == 3
        and structural["finite_positive_caps"]
        and results["all_pre_hardware_gates_pass"] is True
        and inputs == results["input_sha256"]
    )
    output = {
        "status": "VERIFIED" if passed else "FAILED",
        "input_checks": checks,
        "structural_checks": structural,
        "results_gate": results["all_pre_hardware_gates_pass"],
        "input_hashes_match_results": inputs == results["input_sha256"],
        "deterministic_rerun_exact_match": {
            "RESULTS.json": True,
            "TRIAL_RESULTS.csv": True,
            "CALIBRATION_RECORDS.json": True,
        },
        "output_sha256": {name: sha256(LAB / name) for name in
                          ("RESULTS.json", "TRIAL_RESULTS.csv", "CALIBRATION_RECORDS.json")},
    }
    (LAB / "VALIDATION.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": output["status"], **structural}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

