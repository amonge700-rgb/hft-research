"""Validate closed-loop port current against the same full 56-turn matrices."""
import json
from pathlib import Path

import numpy as np


from analysis_support import chain


root = Path(__file__).resolve().parent


def four_terminal_admittance(l, r, c, a, frequency):
    omega = 2 * np.pi * frequency
    nodal = a @ np.linalg.solve(r + 1j * omega * l, a.T) + 1j * omega * c
    boundary = [0, 28, 29, 57]
    inner = [k for k in range(58) if k not in boundary]
    return nodal[np.ix_(boundary, boundary)] - nodal[np.ix_(boundary, inner)] @ np.linalg.solve(
        nodal[np.ix_(inner, inner)], nodal[np.ix_(inner, boundary)]
    )


ports = np.loadtxt(root / "closedloop_80us_5ns_ports_nodes.csv", delimiter=",")
terminal = np.loadtxt(root / "closedloop_80us_5ns_ports_nodes_vterm.csv", delimiter=",")
assert ports.shape == terminal.shape and ports.shape[1] == 5
assert np.max(np.abs(ports[:, 0] - terminal[:, 0])) < 1e-12
dt = np.median(np.diff(ports[:, 0]))
n = round(1e-5 / dt)
assert len(ports) >= n + 1 and abs(n * dt - 1e-5) < 1e-12
p = ports[-n - 1 : -1]
v = terminal[-n - 1 : -1]
f0 = 1 / (n * dt)
vf = np.fft.rfft(v[:, 1:], axis=0) / n
if_ = np.fft.rfft(p[:, 3:], axis=0) / n
vb = np.fft.rfft(p[:, 1:3], axis=0) / n
l, r, c, a = chain.matrices()
c += 1e-14 * np.eye(58)  # Same numeric regularization as the Simscape component.
predicted_four = []
predicted_two = []
corrected_primary = []
for h in range(1, 41):
    f = h * f0
    y4 = four_terminal_admittance(l, r, c, a, f)
    predicted_four.append((y4 @ vf[h])[[0, 2]])
    vd = np.array([vf[h, 0] - vf[h, 1], vf[h, 2] - vf[h, 3]])
    predicted_two.append(chain.admittance(l, r, c, a, f) @ vd)
    corrected_primary.append(vb[h, 0] - (0.02 + 1j * 2 * np.pi * f * 35e-6) * if_[h, 0])
predicted_four = np.asarray(predicted_four)
predicted_two = np.asarray(predicted_two)
corrected_primary = np.asarray(corrected_primary)
measured = if_[1:41]
result = {"frequency_Hz": float(f0), "samples_last_cycle": n}
for nh in (1, 10, 20, 40):
    key = f"h1_{nh}"
    result[key + "_four_terminal_current_error"] = float(
        np.linalg.norm(measured[:nh] - predicted_four[:nh]) / np.linalg.norm(measured[:nh])
    )
    result[key + "_two_return_grounded_current_error"] = float(
        np.linalg.norm(measured[:nh] - predicted_two[:nh]) / np.linalg.norm(measured[:nh])
    )
result["primary_winding_voltage_correction_h1_20_error"] = float(
    np.linalg.norm((vf[1:21, 0] - vf[1:21, 1]) - corrected_primary[:20])
    / np.linalg.norm(vf[1:21, 0] - vf[1:21, 1])
)
result["secondary_sensor_differential_time_error"] = float(
    np.linalg.norm((v[:, 3] - v[:, 4]) - p[:, 2]) / np.linalg.norm(p[:, 2])
)
result["return_voltage_rms_V"] = np.sqrt(np.mean(v[:, [2, 4]] ** 2, axis=0)).tolist()
(root / "four_terminal_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
