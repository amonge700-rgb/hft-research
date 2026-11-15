"""Reapply LAB37's frozen fit/holdout test to four actually logged currents."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB37 = HERE.parent / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"
LAB33 = HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"
sys.path.insert(0, str(LAB33))
sys.path.insert(0, str(LAB37))
from run import (PAIRS, S, basis, energy_coordinates,  # noqa: E402
                 error, matrix_from_z, modal_h, port_y)
from analysis_support import matrices  # noqa: E402


def main():
    path = HERE / "closedloop_80us_5ns_four_current.csv"
    data = np.loadtxt(path, delimiter=",")
    assert data.shape == (16001, 9), data.shape
    t, vterm, currents = data[:, 0], data[:, 1:5], data[:, 5:9]
    dt = float(np.median(np.diff(t)))
    assert np.max(np.abs(np.diff(t) - dt)) < 1e-12
    n = round(10e-6 / dt)
    assert n == 2000 and abs(n * dt - 10e-6) < 1e-12
    old_v = np.loadtxt(LAB33 / "closedloop_80us_5ns_ports_nodes_vterm.csv", delimiter=",")
    old_i = np.loadtxt(LAB33 / "closedloop_80us_5ns_ports_nodes.csv", delimiter=",")
    assert np.max(np.abs(t - old_v[:, 0])) < 1e-12
    assert np.max(np.abs(t - old_i[:, 0])) < 1e-12
    comparison = {
        "voltage_relative_change": error(old_v[:, 1:], vterm),
        "positive_current_relative_change": error(old_i[:, 3:5], currents[:, [0, 2]]),
    }
    segment = slice(-n - 1, -1)
    v = np.fft.rfft(vterm[segment], axis=0) / n
    obs = np.fft.rfft(currents[segment], axis=0)[1:41] / n
    f0 = 1 / (n * dt)

    l, r, c_raw, a = matrices()
    c_full = c_raw + 1e-14 * np.eye(58)
    g_node = np.diag(c_full.sum(axis=1))
    c_mutual = c_full - g_node
    h = modal_h(l, a)
    m_ref = S.T @ h.T @ c_mutual @ h @ S
    m_ref = .5 * (m_ref + m_ref.T)
    g_port = h.T @ g_node @ h
    z_ref = np.array([m_ref[i, j] for i, j in PAIRS]) / 1e-12
    b = basis()

    magnetic, ground, full, design = [], [], [], []
    for harmonic in range(1, 41):
        sh = (1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
        vh = v[harmonic]
        magnetic.append(port_y(sh, l, r, np.zeros_like(c_full), a) @ vh)
        ground.append(sh * g_port @ vh)
        full.append(port_y(sh, l, r, c_full, a) @ vh)
        design.append(np.stack([sh * 1e-12 * bj @ vh for bj in b], axis=-1))
    magnetic, ground, full, design = map(np.asarray, (magnetic, ground, full, design))
    base = magnetic + ground
    reference = base + np.einsum("hij,j->hi", design, z_ref)
    x = np.r_[design[:20].real.reshape(-1, 6), design[:20].imag.reshape(-1, 6)]
    y = obs[:20] - base[:20]
    yr = np.r_[y.real.ravel(), y.imag.ravel()]
    colnorm = np.linalg.norm(x, axis=0)
    xn = x / colnorm
    fit_scaled, _, rank, singular = np.linalg.lstsq(xn, yr, rcond=None)
    z_fit = fit_scaled / colnorm
    fitted = base + np.einsum("hij,j->hi", design, z_fit)
    m_fit = matrix_from_z(z_fit * 1e-12)
    ref_cap = energy_coordinates(m_ref) / 1e-12
    fit_cap = energy_coordinates(m_fit) / 1e-12
    scores = {}
    for label, pred in (("full_56turn_BE", full), ("projected_reference", reference),
                        ("fitted_six_coefficients", fitted)):
        scores[label] = {}
        for band, sl in (("fit_h1_20", slice(0, 20)),
                         ("holdout_h21_40", slice(20, 40))):
            scores[label][band] = {
                "total_current_relative_error": error(obs[sl], pred[sl]),
                "increment_relative_error": error(obs[sl] - magnetic[sl],
                                                  pred[sl] - magnetic[sl]),
                "observed_current_norm_A": float(np.linalg.norm(obs[sl])),
                "observed_increment_norm_A": float(np.linalg.norm(obs[sl] - magnetic[sl])),
            }
    cap_error = np.abs(fit_cap / ref_cap - 1)
    strict_pass = bool(rank == 6 and np.all(np.linalg.eigvalsh(m_fit) > 0)
                       and np.all(cap_error <= .10)
                       and scores["fitted_six_coefficients"]["holdout_h21_40"]
                       ["increment_relative_error"] <= .10)
    result = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "data_columns": ["t", "vp+", "vp-", "vs+", "vs-",
                         "ip+", "ip-", "is+", "is-"],
        "comparison_to_uninstrumented_run": comparison,
        "fit_harmonics": [1, 20], "holdout_harmonics": [21, 40],
        "frequency_Hz": f0, "time_step_s": dt,
        "scaled_design_rank": int(rank),
        "scaled_design_singular_values": singular.tolist(),
        "scaled_design_condition_number": float(singular[0] / singular[-1]),
        "projected_reference_pF": dict(zip(("Cx", "Cd1", "Cd2"), map(float, ref_cap))),
        "fitted_pF": dict(zip(("Cx", "Cd1", "Cd2"), map(float, fit_cap))),
        "relative_parameter_error": dict(zip(("Cx", "Cd1", "Cd2"), map(float, cap_error))),
        "fitted_M_min_eigenvalue_pF": float(np.min(np.linalg.eigvalsh(m_fit)) / 1e-12),
        "scores": scores, "strict_success": strict_pass,
        "caveat": "Actual four-current simulation log; oracle 100-kHz magnetic/ground backgrounds and LF-H IW-only-C references, not physical truth.",
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
