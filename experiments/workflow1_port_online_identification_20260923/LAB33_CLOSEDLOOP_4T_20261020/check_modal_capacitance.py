"""Check whether the measured four-terminal PWM supports a 6-mode CM/DM C model.

This is a diagnostic, not a claim that these frequency-dependent port coordinates
are physical winding capacitances. The teacher remains the 56-turn network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


from analysis_support import chain, solve


ROOT = Path(__file__).resolve().parent


def four_y(l, r, c, incidence, frequency):
    w = 2 * np.pi * frequency
    y = incidence @ np.linalg.solve(r + 1j * w * l, incidence.T) + 1j * w * c
    terminals = [0, 28, 29, 57]
    inner = [i for i in range(58) if i not in terminals]
    return y[np.ix_(terminals, terminals)] - y[np.ix_(terminals, inner)] @ np.linalg.solve(
        y[np.ix_(inner, inner)], y[np.ix_(inner, terminals)]
    )


def outer(a, b=None):
    return np.outer(a, a if b is None else b)


def main():
    port = np.loadtxt(ROOT / "closedloop_80us_5ns_ports_nodes.csv", delimiter=",")
    term = np.loadtxt(ROOT / "closedloop_80us_5ns_ports_nodes_vterm.csv", delimiter=",")
    assert port.shape == term.shape
    dt = np.median(np.diff(port[:, 0]))
    n = round(10e-6 / dt)
    current = np.fft.rfft(port[-n - 1:-1, 3:], axis=0) / n
    voltage = np.fft.rfft(term[-n - 1:-1, 1:], axis=0) / n
    f0 = 1 / (n * dt)
    l, r, c, incidence = chain.matrices()
    c += np.eye(58) * 1e-14
    zero_c = np.zeros_like(c)

    # Orthogonal unit terminal modes: primary/secondary DM, then CM.
    d1 = np.array([1., -1., 0., 0.]) / np.sqrt(2)
    d2 = np.array([0., 0., 1., -1.]) / np.sqrt(2)
    m1 = np.array([1., 1., 0., 0.]) / np.sqrt(2)
    m2 = np.array([0., 0., 1., 1.]) / np.sqrt(2)
    modes = np.column_stack((d1, d2, m1, m2))
    basis = np.array([
        outer(d1), outer(d2), outer(d1, d2) + outer(d2, d1),
        outer(m1), outer(m2), outer(m1, m2) + outer(m2, m1),
    ])
    names = ["DM11", "DM22", "DM12", "CM11", "CM22", "CM12"]

    x = []
    for harmonic in range(1, 41):
        frequency = harmonic * f0
        magnetic = four_y(l, r, zero_c, incidence, frequency) @ voltage[harmonic]
        capacitive = 1j * 2 * np.pi * frequency * 1e-12 * np.einsum(
            "jab,b->ja", basis, voltage[harmonic]
        )
        x.append(np.column_stack((magnetic[[0, 2]], capacitive[:, [0, 2]].T)))
    x = np.asarray(x)
    beta, rank, condition = solve(x[:20], current[1:21])
    pred = np.einsum("hij,j->hi", x, beta)
    column_norm = np.linalg.norm(x[:20].reshape(-1, 7), axis=0)

    y0 = four_y(l, r, zero_c, incidence, f0)
    yf = four_y(l, r, c, incidence, f0)
    reference_c4 = (yf - y0).imag / (2 * np.pi * f0) * 1e12
    reference = np.linalg.lstsq(basis.reshape(6, -1).T, reference_c4.ravel(), rcond=None)[0]
    reference_fit = np.einsum("j,jab->ab", reference, basis)
    modal = modes.T @ reference_c4 @ modes

    # A rank/condition number alone does not establish accuracy. Check how
    # the effective port C changes when 100-kHz R/L is extrapolated upward.
    frequency_drift = {}
    for harmonic in [2, 5, 10, 20, 40]:
        f = harmonic * f0
        effect = (four_y(l, r, c, incidence, f) - four_y(l, r, zero_c, incidence, f))
        effective = effect.imag / (2 * np.pi * f) * 1e12
        frequency_drift[str(harmonic)] = float(
            np.linalg.norm(effective - reference_c4) / np.linalg.norm(reference_c4)
        )

    result = {
        "frequency_Hz": float(f0),
        "model": "symmetric 3 DM + 3 CM effective port-capacitance coordinates",
        "basis_order": names,
        "rank_of_alpha_plus_six": rank,
        "scaled_condition": condition,
        "design_column_norms_for_one_pF": column_norm.tolist(),
        "CM22_to_DM11_column_norm_ratio": float(column_norm[5] / column_norm[1]),
        "magnetic_amplitude": float(beta[0]),
        "identified_modal_coefficients_pF": beta[1:].tolist(),
        "independent_100k_modal_projection_pF": reference.tolist(),
        "independent_100k_six_mode_matrix_residual": float(
            np.linalg.norm(reference_c4 - reference_fit) / np.linalg.norm(reference_c4)
        ),
        "independent_100k_DM_CM_crossblock_norm_pF": float(np.linalg.norm(modal[:2, 2:])),
        "fit_h1_to_h20_current_relative_error": float(
            np.linalg.norm(current[1:21] - pred[:20]) / np.linalg.norm(current[1:21])
        ),
        "heldout_h21_to_h40_current_relative_error": float(
            np.linalg.norm(current[21:41] - pred[20:]) / np.linalg.norm(current[21:41])
        ),
        "effective_C_frequency_drift_relative_to_100k": frequency_drift,
        "warning": "Effective port coefficients are frequency dependent; the six-mode fit is not a physical three-capacitance identification or hardware validation.",
    }
    (ROOT / "modal_capacitance_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
