"""Predictive three-C test on the saved full-network closed-loop DAB waveform."""

from __future__ import annotations

import hashlib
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


def passive_fit(design, observed):
    """Enumerate the eight active sets of three nonnegative C coefficients."""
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


def conditional_fisher(design, harmonics, capacitance_scales):
    if not harmonics:
        return np.zeros((3, 3))
    rows = design[np.asarray(harmonics, dtype=int)]
    j = np.concatenate((rows.real.reshape(-1, 4), rows.imag.reshape(-1, 4)))
    magnetic = j[:, :1]
    capacitance = j[:, 1:] / capacitance_scales
    return capacitance.T @ capacitance - (
        (capacitance.T @ magnetic) @ (magnetic.T @ capacitance) / (magnetic.T @ magnetic).item()
    )


def fisher_select(design, count=10):
    train = design[:20]
    stacked = np.concatenate((train.real.reshape(-1, 4), train.imag.reshape(-1, 4)))
    scales = np.linalg.norm(stacked[:, 1:], axis=0)
    assert np.all(scales > 0)
    selected = []
    while len(selected) < count:
        scores = []
        for h in range(20):
            if h in selected:
                continue
            f = conditional_fisher(train, selected + [h], scales)
            sign, value = np.linalg.slogdet(f + 1e-9 * np.eye(3))
            assert sign > 0
            scores.append((value, -h, h))
        selected.append(max(scores)[2])
    return sorted(selected), scales


def relative_error(observed, predicted):
    return float(np.linalg.norm(observed - predicted) / np.linalg.norm(observed))


def bandlimited(coefficients, count, start=1, stop=40):
    spectrum = np.zeros((count // 2 + 1, coefficients.shape[1]), dtype=complex)
    spectrum[start:stop + 1] = coefficients[start - 1:stop] * count
    return np.fft.irfft(spectrum, n=count, axis=0)


def main():
    port_path = SOURCE / "closedloop_80us_5ns_ports_nodes.csv"
    terminal_path = SOURCE / "closedloop_80us_5ns_ports_nodes_vterm.csv"
    ports = np.loadtxt(port_path, delimiter=",")
    terminal = np.loadtxt(terminal_path, delimiter=",")
    assert ports.shape == terminal.shape and ports.shape[1] == 5
    assert np.max(np.abs(ports[:, 0] - terminal[:, 0])) < 1e-12
    dt = float(np.median(np.diff(ports[:, 0])))
    count = round(10e-6 / dt)
    assert count == 2000 and abs(count * dt - 10e-6) < 1e-12
    segment = slice(-count - 1, -1)
    voltage_t = terminal[segment, 1:]
    voltage = np.fft.rfft(voltage_t, axis=0) / count
    current = np.fft.rfft(ports[segment, 3:], axis=0)[1:41] / count
    f0 = 1 / (count * dt)

    l, r, c, incidence = matrices()
    c = c + 1e-14 * np.eye(58)  # Same numerical C as the closed-loop component.
    zero_c = np.zeros_like(c)
    design, full_be = [], []
    for h in range(1, 41):
        s = (1 - np.exp(-2j * np.pi * h * f0 * dt)) / dt
        vh = voltage[h]
        full_be.append((port_y(s, l, r, c, incidence) @ vh)[[0, 2]])
        magnetic = (port_y(s, l, r, zero_c, incidence) @ vh)[[0, 2]]
        p_plus, p_minus, s_plus, s_minus = vh
        amp = s * 1e-12  # C coordinates are in pF.
        design.append([
            [magnetic[0], amp * (p_plus - p_minus), 0, amp * (p_plus - s_plus)],
            [magnetic[1], 0, amp * (s_plus - s_minus), amp * (s_plus - p_plus)],
        ])
    design = np.asarray(design)
    full_be = np.asarray(full_be)
    magnetic = design[:, :, 0]

    selected, scales = fisher_select(design)
    coefficients = {
        "no_C": np.r_[solve(design[:20, :, :1], current[:20])[0], np.zeros(3)],
        "low10": passive_fit(design[:10], current[:10]),
        "Fisher10": passive_fit(design[selected], current[selected]),
        "full20": passive_fit(design[:20], current[:20]),
    }
    predictions = {name: np.einsum("hij,j->hi", design, beta) for name, beta in coefficients.items()}
    predictions["full_56turn_BE"] = full_be

    # Require exact reproduction of the established LAB34 numerical baselines.
    assert abs(relative_error(current[:20], full_be[:20]) - 0.0024641844219877203) < 1e-8
    assert abs(relative_error(current[20:40], full_be[20:40]) - 0.01565270459508209) < 1e-8
    assert abs(relative_error(current[:20], predictions["full20"][:20]) - 0.002608818204685777) < 1e-8
    assert abs(relative_error(current[20:40], predictions["full20"][20:40]) - 0.679870646057995) < 1e-8

    bands = {"h1_10": (0, 10), "h11_20": (10, 20), "h1_20": (0, 20), "h21_40": (20, 40)}
    metrics = {}
    for name, prediction in predictions.items():
        metrics[name] = {}
        for band, (start, stop) in bands.items():
            observed_increment = current[start:stop] - magnetic[start:stop]
            estimated_increment = prediction[start:stop] - magnetic[start:stop]
            metrics[name][band] = {
                "total_current_relative_error": relative_error(current[start:stop], prediction[start:stop]),
                "incremental_current_relative_error": relative_error(observed_increment, estimated_increment),
                "observed_current_norm_A": float(np.linalg.norm(current[start:stop])),
                "observed_increment_norm_A": float(np.linalg.norm(observed_increment)),
            }

    f_selected = conditional_fisher(design[:20], selected, scales)
    f_full = conditional_fisher(design[:20], list(range(20)), scales)
    fisher_pass = bool(
        all(coefficients["Fisher10"][1:] >= 0)
        and all(
            metrics["Fisher10"][band]["total_current_relative_error"]
            < metrics["low10"][band]["total_current_relative_error"]
            for band in ("h11_20", "h21_40")
        )
        and any(
            metrics["Fisher10"][band]["total_current_relative_error"]
            < metrics["no_C"][band]["total_current_relative_error"]
            for band in ("h11_20", "h21_40")
        )
    )
    results = {
        "source": "LAB33 unchanged 56-turn COMSOL R/L/C + nonideal DAB closed loop; 70-80 us cycle",
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (port_path, terminal_path)
        },
        "dt_s": dt,
        "frequency_Hz": f0,
        "selected_harmonics_1based": [h + 1 for h in selected],
        "fisher_conditional_eigenvalues_selected": np.linalg.eigvalsh(f_selected).tolist(),
        "fisher_conditional_eigenvalues_full20": np.linalg.eigvalsh(f_full).tolist(),
        "coefficients_alpha_Cp_Cs_Cps_pF": {k: v.tolist() for k, v in coefficients.items()},
        "metrics": metrics,
        "fisher10_predeclared_predictive_gain": fisher_pass,
        "caveat": "One numerical operating point, no hardware, no independent physical three-C labels, no CNN transfer.",
    }
    assert all(np.all(np.isfinite(v)) for v in predictions.values())
    (HERE / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    headings = ["harmonic", "frequency_Hz", "observed_current_norm_A", "observed_increment_norm_A"]
    columns = [np.arange(1, 41), np.arange(1, 41) * f0,
               np.linalg.norm(current, axis=1), np.linalg.norm(current - magnetic, axis=1)]
    for name, prediction in predictions.items():
        headings += [f"{name}_residual_norm_A", f"{name}_increment_residual_norm_A"]
        columns += [np.linalg.norm(current - prediction, axis=1),
                    np.linalg.norm((current - magnetic) - (prediction - magnetic), axis=1)]
    np.savetxt(HERE / "spectra.csv", np.column_stack(columns), delimiter=",", comments="",
               header=",".join(headings))

    time_us = (ports[segment, 0] - ports[segment, 0][0]) * 1e6
    current_time = bandlimited(current, count)
    magnetic_time = bandlimited(magnetic, count)
    heldout_time = bandlimited(current, count, 21, 40)
    edge_headings = ["time_us", "vp_diff_V", "vs_diff_V", "primary_observed_band_A",
                     "secondary_observed_band_A", "primary_increment_observed_A",
                     "secondary_increment_observed_A", "primary_observed_heldout_A",
                     "secondary_observed_heldout_A"]
    edge_columns = [time_us, voltage_t[:, 0] - voltage_t[:, 1],
                    voltage_t[:, 2] - voltage_t[:, 3], current_time[:, 0], current_time[:, 1],
                    (current_time - magnetic_time)[:, 0], (current_time - magnetic_time)[:, 1],
                    heldout_time[:, 0], heldout_time[:, 1]]
    for name, prediction in predictions.items():
        predicted_time = bandlimited(prediction, count)
        predicted_heldout = bandlimited(prediction, count, 21, 40)
        edge_headings += [f"primary_{name}_band_A", f"secondary_{name}_band_A",
                          f"primary_{name}_increment_A", f"secondary_{name}_increment_A",
                          f"primary_{name}_heldout_A", f"secondary_{name}_heldout_A"]
        edge_columns += [predicted_time[:, 0], predicted_time[:, 1],
                         (predicted_time - magnetic_time)[:, 0],
                         (predicted_time - magnetic_time)[:, 1],
                         predicted_heldout[:, 0], predicted_heldout[:, 1]]
    np.savetxt(HERE / "edge_curves.csv", np.column_stack(edge_columns), delimiter=",", comments="",
               header=",".join(edge_headings))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
