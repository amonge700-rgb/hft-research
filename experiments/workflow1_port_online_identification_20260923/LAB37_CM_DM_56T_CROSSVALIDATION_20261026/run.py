"""Fixed-protocol WF1 modal-C cross-validation on saved LAB33 DAB data."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"
sys.path.insert(0, str(SOURCE))
from analysis_support import matrices  # noqa: E402

T = np.array([[1., -1., 0., 0.], [0., 0., 1., -1.], [.5, .5, -.5, -.5]])
S = np.array([[.5, 0., .5], [-.5, 0., .5], [0., .5, -.5], [0., -.5, -.5]])
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
PORT = [0, 28, 29, 57]
INTERIOR = [i for i in range(58) if i not in PORT]
MEASURED = [0, 2]


def port_y(s, l, r, c, a):
    y = a @ np.linalg.solve(r + s * l, a.T) + s * c
    yip = y[np.ix_(INTERIOR, PORT)]
    return y[np.ix_(PORT, PORT)] - y[np.ix_(PORT, INTERIOR)] @ np.linalg.solve(
        y[np.ix_(INTERIOR, INTERIOR)], yip
    )


def modal_h(l, a):
    yl = a @ np.linalg.solve(l, a.T)
    h = np.zeros((58, 4))
    h[PORT] = np.eye(4)
    h[INTERIOR] = -np.linalg.solve(yl[np.ix_(INTERIOR, INTERIOR)],
                                     yl[np.ix_(INTERIOR, PORT)])
    return h


def basis():
    out = []
    for i, j in PAIRS:
        b = np.zeros((3, 3))
        b[i, j] = 1.
        b[j, i] = 1.
        out.append(T.T @ b @ T)
    return np.array(out)


def matrix_from_z(z):
    m = np.zeros((3, 3))
    for coefficient, (i, j) in zip(z, PAIRS):
        m[i, j] = coefficient
        m[j, i] = coefficient
    return m


def energy_coordinates(m):
    cx = m[2, 2]
    residual = m[:2, :2] - np.outer(m[:2, 2], m[:2, 2]) / cx
    return np.array([cx, residual[0, 0],
                     residual[1, 1] - residual[0, 1] ** 2 / residual[0, 0]])


def error(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs = [SOURCE / x for x in [
        "closedloop_80us_5ns_ports_nodes.csv",
        "closedloop_80us_5ns_ports_nodes_vterm.csv",
        "LAB30_L56_100KHZ_20261020.csv", "LAB30_R56_100KHZ_20261020.csv",
        "LAB29_CNODE_IW56_20261020.csv"]]
    ports = np.loadtxt(inputs[0], delimiter=",")
    vterm = np.loadtxt(inputs[1], delimiter=",")
    assert ports.shape == vterm.shape and ports.shape[1] == 5
    assert np.max(np.abs(ports[:, 0] - vterm[:, 0])) < 1e-12
    dt = float(np.median(np.diff(ports[:, 0])))
    n = round(10e-6 / dt)
    assert n == 2000 and abs(n * dt - 10e-6) < 1e-12
    segment = slice(-n - 1, -1)
    v = np.fft.rfft(vterm[segment, 1:], axis=0) / n
    obs = np.fft.rfft(ports[segment, 3:], axis=0)[1:41] / n
    f0 = 1 / (n * dt)

    l, r, c_raw, a = matrices()
    c_full = c_raw + 1e-14 * np.eye(58)  # LAB33 numeric ground stabilization.
    g_node = np.diag(c_full.sum(axis=1))
    c_mutual = c_full - g_node
    h = modal_h(l, a)
    assert np.max(np.abs(h @ np.ones(4) - np.ones(58))) < 1e-7
    m_ref = S.T @ h.T @ c_mutual @ h @ S
    m_ref = .5 * (m_ref + m_ref.T)
    assert np.min(np.linalg.eigvalsh(m_ref)) > 0
    g_port = h.T @ g_node @ h
    z_ref = np.array([m_ref[i, j] for i, j in PAIRS]) / 1e-12
    b = basis()

    magnetic = []
    ground = []
    full = []
    design = []
    for harmonic in range(1, 41):
        sh = (1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
        vh = v[harmonic]
        mag = (port_y(sh, l, r, np.zeros_like(c_full), a) @ vh)[MEASURED]
        magnetic.append(mag)
        ground.append((sh * g_port @ vh)[MEASURED])
        full.append((port_y(sh, l, r, c_full, a) @ vh)[MEASURED])
        design.append(np.stack([(sh * 1e-12 * bj @ vh)[MEASURED] for bj in b], axis=-1))
    magnetic = np.asarray(magnetic)
    ground = np.asarray(ground)
    full = np.asarray(full)
    design = np.asarray(design)
    base = magnetic + ground
    reduced_ref = base + np.einsum("hij,j->hi", design, z_ref)

    # The complete four-current design below is a structural counterfactual,
    # not an additional measured channel or an input to the two-current fit.
    four_design = np.asarray([
        np.stack([((1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
                   * 1e-12 * bj @ v[harmonic]) for bj in b], axis=-1)
        for harmonic in range(1, 21)
    ])

    x = np.r_[design[:20].real.reshape(-1, 6), design[:20].imag.reshape(-1, 6)]
    y = obs[:20] - base[:20]
    yr = np.r_[y.real.ravel(), y.imag.ravel()]
    colnorm = np.linalg.norm(x, axis=0)
    xn = x / colnorm
    fit_scaled, _, rank, singular = np.linalg.lstsq(xn, yr, rcond=None)
    z_fit = fit_scaled / colnorm
    reduced_fit = base + np.einsum("hij,j->hi", design, z_fit)
    yfull = full[:20] - base[:20]
    yfull_r = np.r_[yfull.real.ravel(), yfull.imag.ravel()]
    full_fit_scaled = np.linalg.lstsq(xn, yfull_r, rcond=None)[0]
    z_full_fit = full_fit_scaled / colnorm
    reduced_fit_to_full = base + np.einsum("hij,j->hi", design, z_full_fit)
    m_fit = matrix_from_z(z_fit * 1e-12)
    eig_fit = np.linalg.eigvalsh(m_fit)
    ref_cap = energy_coordinates(m_ref) / 1e-12
    fit_cap = energy_coordinates(m_fit) / 1e-12
    four_x = np.r_[four_design.real.reshape(-1, 6), four_design.imag.reshape(-1, 6)]
    four_sv = np.linalg.svd(four_x / np.linalg.norm(four_x, axis=0), compute_uv=False)
    two_sv = np.linalg.svd(xn, compute_uv=False)
    cm = (T @ v.T)[2]
    null_u = np.array([-.5, .5, 1.])
    null_m = np.outer(null_u, null_u)
    null_terminal = T.T @ null_m @ T
    assert np.max(np.abs(null_terminal[MEASURED])) < 1e-14

    predictions = {"full_56turn_BE": full,
                   "projected_reference": reduced_ref,
                   "fitted_six_coefficients": reduced_fit,
                   "fit_to_full_replay": reduced_fit_to_full}
    scores = {}
    for label, p in predictions.items():
        scores[label] = {}
        for band, sl in [("fit_h1_20", slice(0, 20)), ("holdout_h21_40", slice(20, 40))]:
            scores[label][band] = {
                "total_current_relative_error": error(obs[sl], p[sl]),
                "increment_relative_error": error(obs[sl] - magnetic[sl], p[sl] - magnetic[sl]),
                "observed_current_norm_A": float(np.linalg.norm(obs[sl])),
                "observed_increment_norm_A": float(np.linalg.norm(obs[sl] - magnetic[sl])),
            }

    assert abs(scores["full_56turn_BE"]["fit_h1_20"]["total_current_relative_error"]
               - 0.0024641844219877203) < 1e-8
    assert abs(scores["full_56turn_BE"]["holdout_h21_40"]["total_current_relative_error"]
               - 0.01565270459508209) < 1e-8
    strict_pass = bool(np.all(eig_fit > 0) and
                       np.all(np.abs(fit_cap / ref_cap - 1) <= .10) and
                       scores["fitted_six_coefficients"]["holdout_h21_40"]["increment_relative_error"] <= .10)
    result = {
        "input_sha256": {p.name: sha256(p) for p in inputs},
        "frequency_Hz": f0, "time_step_s": dt,
        "measured_current_channels": ["primary_positive", "secondary_positive"],
        "fit_harmonics": [1, 20], "holdout_harmonics": [21, 40],
        "projected_reference_pF": dict(zip(["Cx", "Cd1", "Cd2"], map(float, ref_cap))),
        "fitted_pF": dict(zip(["Cx", "Cd1", "Cd2"], map(float, fit_cap))),
        "relative_parameter_error": dict(zip(["Cx", "Cd1", "Cd2"],
                                             map(float, np.abs(fit_cap / ref_cap - 1)))),
        "reference_M_pF": (m_ref / 1e-12).tolist(),
        "fitted_M_pF": (m_fit / 1e-12).tolist(),
        "fitted_M_min_eigenvalue_pF": float(np.min(eig_fit) / 1e-12),
        "scaled_design_rank": int(rank), "scaled_design_singular_values": singular.tolist(),
        "scaled_design_condition_number": float(singular[0] / singular[-1]),
        "two_current_singular_values": two_sv.tolist(),
        "unmeasured_four_current_singular_values": four_sv.tolist(),
        "interwinding_cm_harmonic_1_40_norm_V": float(np.linalg.norm(cm[1:41])),
        "two_current_exact_null_modal_vector": null_u.tolist(),
        "fit_to_full_replay_reference_error": dict(zip(["Cx", "Cd1", "Cd2"],
            map(float, np.abs(energy_coordinates(matrix_from_z(z_full_fit * 1e-12))
                              / 1e-12 / ref_cap - 1)))),
        "scores": scores, "strict_success": strict_pass,
        "caveat": "Two-current fixed-background adaptation; IW-only C and 100-kHz R/L are model-defined, not hardware truth."
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savetxt(HERE / "harmonic_errors.csv", np.column_stack((
        np.arange(1, 41), np.linalg.norm(obs - full, axis=1),
        np.linalg.norm(obs - reduced_ref, axis=1), np.linalg.norm(obs - reduced_fit, axis=1),
        np.linalg.norm(obs - magnetic, axis=1))), delimiter=",",
        header="harmonic,full_abs_A,reference_abs_A,fit_abs_A,increment_abs_A", comments="")
    print(json.dumps({k: result[k] for k in ["projected_reference_pF", "fitted_pF",
                       "relative_parameter_error", "fitted_M_min_eigenvalue_pF",
                       "scaled_design_rank", "scaled_design_condition_number", "scores",
                       "strict_success"]}, indent=2))


if __name__ == "__main__":
    main()
