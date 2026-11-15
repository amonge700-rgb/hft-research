"""Fit the three-C port model after removing the known external Ll1 drop."""
import json
from pathlib import Path

import numpy as np


from analysis_support import magnetic_network, chain, solve


root = Path(__file__).resolve().parent


data = np.genfromtxt(root / "last_cycle_100k.csv", delimiter=",", names=True)
assert data.dtype.names == ("time_s", "vp_V", "vs_V", "ip_A", "is_A")
t = data["time_s"]
dt = np.median(np.diff(t))
assert np.max(np.abs(np.diff(t) / dt - 1)) < 1e-5
n = len(t)
f0 = 1 / (n * dt)
v_bridge = np.fft.rfft(np.column_stack((data["vp_V"], data["vs_V"])), axis=0) / n
current = np.fft.rfft(np.column_stack((data["ip_A"], data["is_A"])), axis=0) / n
Lext_H = 35e-6  # DAB_PowerCircuit/Ll1: l=LTyp, design sheet LTyp=35 uH.
Rext_Ohm = 0.02  # DAB_PowerCircuit/Ll1: r=0.02 Ohm.
l, r, graph = magnetic_network()
c = np.loadtxt(root / "LAB29_CNODE_IW56_20261020.csv", delimiter=",")
rows = []
full_current = []
for h in range(1, 41):
    omega = 2 * np.pi * h * f0
    vp = v_bridge[h, 0] - (Rext_Ohm + 1j * omega * Lext_H) * current[h, 0]
    vs = v_bridge[h, 1]
    v = np.array([vp, vs])
    im = chain.admittance(l, r, np.zeros((58, 58)), graph, h * f0) @ v
    full_current.append(chain.admittance(l, r, c, graph, h * f0) @ v)
    scale = 1j * omega * 1e-12
    rows.append([[im[0], scale * vp, 0, scale * (vp - vs)],
                 [im[1], 0, scale * vs, scale * (vs - vp)]])
x = np.asarray(rows)
full_current = np.asarray(full_current)
beta, rank, condition = solve(x[:20], current[1:21])
pred = np.einsum("hij,j->hi", x, beta)
reference = np.array([21.3045814394, 15.2814479241, 39.7971431564])
result = {
    "source": "last_cycle_100k.csv",
    "voltage_definition": "winding primary = bridge Vpinv - (0.02+jw*35e-6)*primary current; secondary = Vsinv",
    "Lext_H": Lext_H,
    "Rext_Ohm": Rext_Ohm,
    "frequency_Hz": float(f0),
    "rank": rank,
    "scaled_condition": condition,
    "magnetic_amplitude": float(beta[0]),
    "three_capacitances_pF": beta[1:].tolist(),
    "internal_100k_reference_pF": reference.tolist(),
    "relative_error_to_internal_reference": (np.abs(beta[1:] - reference) / reference).tolist(),
    "fit_total_current_error": float(np.linalg.norm(current[1:21] - pred[:20]) / np.linalg.norm(current[1:21])),
    "heldout_total_current_error": float(np.linalg.norm(current[21:41] - pred[20:]) / np.linalg.norm(current[21:41])),
    "full_matrix_two_return_grounded_h1_20_error": float(
        np.linalg.norm(current[1:21] - full_current[:20]) / np.linalg.norm(current[1:21])
    ),
    "limitation": "Fixed 100-kHz R/L extrapolated over harmonics; backward-Euler 5-ns waveform, no hardware truth.",
}
(root / "winding_port_identification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
