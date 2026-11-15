"""Predeclared consecutive-cycle 1.1--2 MHz steady-state gate."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, DT = 2000, 5e-9
V_LIMIT_PCT, I_LIMIT_PCT = 1., 2.


def main() -> None:
    results = {"gate": {"band_harmonics": [11, 20], "last_adjacent_pairs": 3,
                        "voltage_limit_pct": V_LIMIT_PCT, "current_limit_pct": I_LIMIT_PCT},
               "conditions": {}}
    rows = []
    for mode in ("H0", "H2", "H3"):
        path = HERE / f"{mode}_160us.csv"
        if not path.is_file():
            continue
        raw = np.loadtxt(path, delimiter=",")
        assert raw.shape == (16*N+1, 9)
        assert abs(raw[-1, 0]-1.6e-4) < 1e-12
        assert np.max(abs(np.diff(raw[:, 0])-DT)) < 1e-12
        assert np.all(np.isfinite(raw))
        v = np.array([np.fft.rfft(raw[k*N:(k+1)*N, 1:5], axis=0)[11:21]
                      for k in range(16)])
        i = np.array([np.fft.rfft(raw[k*N:(k+1)*N, 5:9], axis=0)[11:21]
                      for k in range(16)])
        drift = []
        for k in range(1, 16):
            dv = float(100*np.linalg.norm(v[k]-v[k-1])/np.linalg.norm(v[k]))
            di = float(100*np.linalg.norm(i[k]-i[k-1])/np.linalg.norm(i[k]))
            drift.append({"later_cycle": k+1, "voltage_pct": dv, "current_pct": di})
            rows.append([mode, k+1, dv, di])
        last = drift[-3:]
        passed = all(x["voltage_pct"] < V_LIMIT_PCT and x["current_pct"] < I_LIMIT_PCT
                     for x in last)
        results["conditions"][mode] = {"file": str(path), "last_three_pairs": last,
                                        "gate_pass": passed, "all_pairs": drift}
    with (HERE / "cycle_drift.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["condition", "later_cycle", "h11_20_voltage_drift_pct", "h11_20_current_drift_pct"])
        writer.writerows(rows)
    (HERE / "steady_gate.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {"pass": v["gate_pass"], "last_three": v["last_three_pairs"]}
                      for k, v in results["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
