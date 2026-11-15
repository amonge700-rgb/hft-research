"""Extract the final 100-kHz cycle and quantify cycle-to-cycle drift."""
import json
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
x = np.loadtxt(root / "closedloop_80us_5ns_ports.csv", delimiter=",")
assert x.shape[1] == 5 and np.all(np.isfinite(x))
dt = np.median(np.diff(x[:, 0]))
n = round(1e-5 / dt)
assert n >= 100 and len(x) >= 2 * n + 1
assert np.max(np.abs(np.diff(x[:, 0]) / dt - 1)) < 1e-5
last = x[-n - 1 : -1]
previous = x[-2 * n - 1 : -n - 1]
assert len(last) == len(previous) == n
assert abs((last[-1, 0] - last[0, 0] + dt) - 1e-5) < 1e-12
relative = np.linalg.norm(last[:, 1:] - previous[:, 1:], axis=0) / np.linalg.norm(
    last[:, 1:], axis=0
)
np.savetxt(
    root / "last_cycle_100k.csv",
    last,
    delimiter=",",
    header="time_s,vp_V,vs_V,ip_A,is_A",
    comments="",
)
result = {
    "sample_interval_s": float(dt),
    "last_cycle_start_s": float(last[0, 0]),
    "last_cycle_end_exclusive_s": float(x[-1, 0]),
    "samples": n,
    "frequency_Hz": float(1 / (n * dt)),
    "adjacent_cycle_relative_l2": dict(zip(("vp", "vs", "ip", "is"), relative.tolist())),
    "near_periodic_5pct": bool(np.max(relative) < 0.05),
}
(root / "cycle_stability.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
