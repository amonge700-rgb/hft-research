"""Fit the existing passive Cp/Cs/Cps topology using actual four-terminal voltages."""
import json
from pathlib import Path

import numpy as np


from analysis_support import chain, solve


root = Path(__file__).resolve().parent


def four_y(l, r, c, a, f):
    nodal = a @ np.linalg.solve(r + 2j * np.pi * f * l, a.T) + 2j * np.pi * f * c
    b = [0, 28, 29, 57]
    inner = [k for k in range(58) if k not in b]
    return nodal[np.ix_(b, b)] - nodal[np.ix_(b, inner)] @ np.linalg.solve(
        nodal[np.ix_(inner, inner)], nodal[np.ix_(inner, b)]
    )


ports = np.loadtxt(root / "closedloop_80us_5ns_ports_nodes.csv", delimiter=",")
terminal = np.loadtxt(root / "closedloop_80us_5ns_ports_nodes_vterm.csv", delimiter=",")
assert ports.shape == terminal.shape and np.max(abs(ports[:, 0] - terminal[:, 0])) < 1e-12
dt = np.median(np.diff(ports[:, 0]))
n = round(1e-5 / dt)
p = ports[-n - 1 : -1]
v = terminal[-n - 1 : -1]
f0 = 1 / (n * dt)
vf = np.fft.rfft(v[:, 1:], axis=0) / n
current = np.fft.rfft(p[:, 3:], axis=0) / n
l, r, c, a = chain.matrices()
c += 1e-14 * np.eye(58)
zero_c = np.zeros_like(c)
x = []
for h in range(1, 41):
    omega = 2 * np.pi * h * f0
    v0, v1, v2, v3 = vf[h]
    im = (four_y(l, r, zero_c, a, h * f0) @ vf[h])[[0, 2]]
    scale = 1j * omega * 1e-12
    x.append([[im[0], scale * (v0 - v1), 0, scale * (v0 - v2)],
              [im[1], 0, scale * (v2 - v3), scale * (v2 - v0)]])
x = np.asarray(x)
beta, rank, condition = solve(x[:20], current[1:21])
pred = np.einsum("hij,j->hi", x, beta)

basis = []
for vector in ([1, -1, 0, 0], [0, 0, 1, -1], [1, 0, -1, 0]):
    vector = np.asarray(vector)
    basis.append(np.outer(vector, vector))
basis = np.asarray(basis)
full_c4 = (four_y(l, r, c, a, 100e3) - four_y(l, r, zero_c, a, 100e3)).imag / (2 * np.pi * 100e3) * 1e12
reference = np.linalg.lstsq(basis.reshape(3, -1).T, full_c4.ravel(), rcond=None)[0]
reference_matrix = np.einsum("j,jab->ab", reference, basis)
result = {
    "frequency_Hz": float(f0),
    "topology": "Cp across p1-n1; Cs across p2-n2; Cps between p1 and p2",
    "rank": rank,
    "scaled_condition": condition,
    "magnetic_amplitude": float(beta[0]),
    "identified_three_c_pF": beta[1:].tolist(),
    "independent_100k_four_terminal_projection_pF": reference.tolist(),
    "four_terminal_capacitance_matrix_pF": full_c4.tolist(),
    "four_terminal_capacitance_eigenvalues_pF": np.linalg.eigvalsh((full_c4 + full_c4.T) / 2).tolist(),
    "four_terminal_projection_matrix_relative_error": float(np.linalg.norm(full_c4 - reference_matrix) / np.linalg.norm(full_c4)),
    "fit_total_current_error": float(np.linalg.norm(current[1:21] - pred[:20]) / np.linalg.norm(current[1:21])),
    "heldout_total_current_error": float(np.linalg.norm(current[21:41] - pred[20:]) / np.linalg.norm(current[21:41])),
    "warning": "Reference is an internal 100-kHz matrix projection, not measured capacitance; R/L held constant to 4 MHz.",
}
(root / "four_terminal_three_c_identification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
