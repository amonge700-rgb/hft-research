"""Compare continuous and solver-matched 4T models on the closed-loop DAB record."""
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"
sys.path.insert(0, str(SOURCE))
from analysis_support import matrices, solve  # noqa: E402


def port_y(s, l, r, c, incidence):
    y = incidence @ np.linalg.solve(r + s * l, incidence.T) + s * c
    boundary = [0, 28, 29, 57]
    interior = [k for k in range(58) if k not in boundary]
    return y[np.ix_(boundary, boundary)] - y[np.ix_(boundary, interior)] @ np.linalg.solve(
        y[np.ix_(interior, interior)], y[np.ix_(interior, boundary)]
    )


def relative_error(observed, predicted):
    return float(np.linalg.norm(observed - predicted) / np.linalg.norm(observed))


def passive_fit(design, observed):
    """Enumerate nonnegative branch active sets; leave magnetic scale free."""
    best = None
    for mask in range(8):
        active = [0] + [j + 1 for j in range(3) if mask & (1 << j)]
        values, _, _ = solve(design[:, :, active], observed)
        candidate = np.zeros(4)
        candidate[active] = values
        if candidate[0] <= 0 or np.min(candidate[1:]) < -1e-10:
            continue
        loss = np.linalg.norm(observed - np.einsum("hij,j->hi", design, candidate))
        if best is None or loss < best[0]:
            best = (loss, candidate)
    assert best is not None
    return best[1]


def main():
    ports = np.loadtxt(SOURCE / "closedloop_80us_5ns_ports_nodes.csv", delimiter=",")
    terminal = np.loadtxt(SOURCE / "closedloop_80us_5ns_ports_nodes_vterm.csv", delimiter=",")
    assert ports.shape == terminal.shape and ports.shape[1] == 5
    assert np.max(np.abs(ports[:, 0] - terminal[:, 0])) < 1e-12
    dt = float(np.median(np.diff(ports[:, 0])))
    n = round(10e-6 / dt)
    assert n == 2000 and abs(n * dt - 10e-6) < 1e-12
    voltage = np.fft.rfft(terminal[-n - 1 : -1, 1:], axis=0) / n
    current = np.fft.rfft(ports[-n - 1 : -1, 3:], axis=0)[1:41] / n
    f0 = 1 / (n * dt)

    l, r, c, incidence = matrices()
    c = c + 1e-14 * np.eye(58)  # Match the closed-loop component.
    zero_c = np.zeros_like(c)
    full_continuous, full_be, design = [], [], []
    for harmonic in range(1, 41):
        f = harmonic * f0
        sc = 2j * np.pi * f
        sb = (1 - np.exp(-sc * dt)) / dt
        vh = voltage[harmonic]
        full_continuous.append((port_y(sc, l, r, c, incidence) @ vh)[[0, 2]])
        full_be.append((port_y(sb, l, r, c, incidence) @ vh)[[0, 2]])
        magnetic = (port_y(sb, l, r, zero_c, incidence) @ vh)[[0, 2]]
        v0, v1, v2, v3 = vh
        amp = sb * 1e-12
        design.append([
            [magnetic[0], amp * (v0 - v1), 0, amp * (v0 - v2)],
            [magnetic[1], 0, amp * (v2 - v3), amp * (v2 - v0)],
        ])
    full_continuous = np.asarray(full_continuous)
    full_be = np.asarray(full_be)
    design = np.asarray(design)
    beta, rank, condition = solve(design[:20], current[:20])
    passive = passive_fit(design[:20], current[:20])
    predicted = np.einsum("hij,j->hi", design, beta)
    predicted_passive = np.einsum("hij,j->hi", design, passive)

    s0 = 2j * np.pi * f0
    effect = (port_y(s0, l, r, c, incidence) - port_y(s0, l, r, zero_c, incidence)).imag / (2 * np.pi * f0) * 1e12
    basis = np.array([
        np.outer(q, q) for q in ([1, -1, 0, 0], [0, 0, 1, -1], [1, 0, -1, 0])
    ])
    reference = np.linalg.lstsq(basis.reshape(3, -1).T, effect.ravel(), rcond=None)[0]
    projection = np.einsum("j,jab->ab", reference, basis)
    bands = {}
    for name, start, stop in (("h1_5", 0, 5), ("h6_20", 5, 20), ("h1_20", 0, 20), ("h21_40", 20, 40)):
        sl = slice(start, stop)
        bands[name] = {
            "current_spectrum_norm_A": float(np.linalg.norm(current[sl])),
            "full_continuous_error": relative_error(current[sl], full_continuous[sl]),
            "full_be_error": relative_error(current[sl], full_be[sl]),
            "three_c_be_error": relative_error(current[sl], predicted[sl]),
            "passive_three_c_be_error": relative_error(current[sl], predicted_passive[sl]),
        }
    result = {
        "source": "LAB33 80-us closed-loop nonideal DAB with full COMSOL 56-turn R/L/C",
        "dt_s": dt,
        "frequency_Hz": f0,
        "training_harmonics": [1, 20],
        "heldout_harmonics": [21, 40],
        "bands": bands,
        "unconstrained_beta_alpha_Cp_Cs_Cps_pF": beta.tolist(),
        "passive_beta_alpha_Cp_Cs_Cps_pF": passive.tolist(),
        "three_c_rank": rank,
        "three_c_scaled_condition": condition,
        "conditional_100k_four_terminal_projection_Cp_Cs_Cps_pF": reference.tolist(),
        "three_c_full_matrix_relative_residual": relative_error(effect, projection),
        "forward_match_pass": bands["h1_20"]["full_be_error"] < 0.05 and bands["h21_40"]["full_be_error"] < 0.05,
        "three_c_match_pass": bool(
            np.all(beta[1:] >= 0)
            and bands["h21_40"]["three_c_be_error"] < 0.05
            and np.all(np.abs(beta[1:] - reference) / np.abs(reference) < 0.10)
        ),
        "limits": "One already-run numerical DAB condition; 100-kHz conditional reference, not hardware truth; no new excitation.",
    }
    assert np.all(np.isfinite(full_be)) and np.all(np.isfinite(predicted))
    (HERE / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = np.column_stack((
        np.arange(1, 41), np.arange(1, 41) * f0,
        np.linalg.norm(current, axis=1),
        np.linalg.norm(current - full_continuous, axis=1),
        np.linalg.norm(current - full_be, axis=1),
        np.linalg.norm(current - predicted, axis=1),
        np.linalg.norm(current - predicted_passive, axis=1),
    ))
    np.savetxt(HERE / "harmonics.csv", rows, delimiter=",", comments="",
               header="harmonic,frequency_Hz,current_norm_A,full_continuous_residual_A,full_be_residual_A,three_c_be_residual_A,passive_three_c_be_residual_A")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
