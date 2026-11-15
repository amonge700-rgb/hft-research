"""Compare two Backward-Euler discretizations, not against hardware truth."""
import json
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
fine = np.loadtxt(root / "closedloop_10us_ports.csv", delimiter=",")
coarse = np.loadtxt(root / "closedloop_10us_5ns_ports.csv", delimiter=",")
assert fine.shape[1] == coarse.shape[1] == 5
assert abs(fine[-1, 0] - coarse[-1, 0]) < 1e-15
assert np.all(np.diff(fine[:, 0]) > 0) and np.all(np.diff(coarse[:, 0]) > 0)
assert np.all(np.isfinite(fine)) and np.all(np.isfinite(coarse))
fine_on_coarse = np.column_stack(
    [np.interp(coarse[:, 0], fine[:, 0], fine[:, k]) for k in range(1, 5)]
)
coarse_values = coarse[:, 1:]
mask = coarse[:, 0] >= 5e-9  # Remove the single initialized-current impulse.
result = {"fine_step_ns": 1, "coarse_step_ns": 5, "f0_Hz": 100000}
for idx, name in enumerate(("vp", "vs", "ip", "is")):
    a = fine_on_coarse[mask, idx]
    b = coarse_values[mask, idx]
    result[name + "_time_l2_rel"] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    fa = np.fft.rfft(fine_on_coarse[:, idx]) / len(coarse)
    fb = np.fft.rfft(coarse_values[:, idx]) / len(coarse)
    for nh in (10, 20):
        result[f"{name}_h1_{nh}_l2_rel"] = float(
            np.linalg.norm(fa[1 : nh + 1] - fb[1 : nh + 1])
            / np.linalg.norm(fa[1 : nh + 1])
        )
(root / "solver_step_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
