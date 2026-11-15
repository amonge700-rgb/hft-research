"""Fit three port capacitances from raw 100-kHz DAB port currents.

The teacher is the full 56-turn field network. The estimator sees total
current and a COMSOL-derived magnetic response shape, but not its amplitude.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT  # LAB33 archive keeps the required source matrices locally.
sys.path.insert(0, str(SOURCE))
import replay_56turn_ports as chain  # noqa: E402


def realify(a: np.ndarray) -> np.ndarray:
    return np.concatenate((a.real.reshape(-1, a.shape[-1]), a.imag.reshape(-1, a.shape[-1])))


def solve(a: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int, float]:
    b = np.r_[y.real.ravel(), y.imag.ravel()]
    x = realify(a)
    scale = np.linalg.norm(x, axis=0)
    assert np.all(scale > 0)
    xn = x / scale
    beta, _, rank, singular = np.linalg.lstsq(xn, b, rcond=None)
    return beta / scale, int(rank), float(singular[0] / singular[-1])


def main() -> None:
    t, v, vf, f0 = chain.voltage_window()
    assert abs(f0 - 100_000) < 1
    l, r, c, graph = chain.matrices()
    zero_c = np.zeros_like(c)
    x, total, magnetic = [], [], []
    for h in range(1, 41):
        f = h * f0
        ym = chain.admittance(l, r, zero_c, graph, f)
        yf = chain.admittance(l, r, c, graph, f)
        vh = vf[h]
        im = ym @ vh
        magnetic.append(im)
        total.append(yf @ vh)
        v1, v2 = vh
        cp = 1j * 2 * np.pi * f * 1e-12
        x.append(np.array([[im[0], cp*v1, 0, cp*(v1-v2)],
                           [im[1], 0, cp*v2, cp*(v2-v1)]]))
    x, total, magnetic = map(np.asarray, (x, total, magnetic))
    assert x.shape == (40, 2, 4)
    train = slice(0, 20)
    raw, rank, condition = solve(x[train], total[train])
    exact, _, _ = solve(x[train, :, 1:], total[train] - magnetic[train])
    archived = json.loads((SOURCE / "one_way_56turn_result.json").read_text(encoding="utf-8"))
    assert np.allclose(exact, archived["low20_fit_pF"], rtol=0, atol=1e-8)
    yref = chain.admittance(l, r, c, graph, 100e3) - chain.admittance(l, r, zero_c, graph, 100e3)
    ceq = yref.imag / (2 * np.pi * 100e3) * 1e12
    reference = np.array([ceq[0, 0] + ceq[0, 1], ceq[1, 1] + ceq[0, 1], -ceq[0, 1]])
    assert np.max(np.abs(reference - np.array([21.3045814394, 15.2814479241, 39.7971431564]))) < 1e-6
    predicted = np.einsum("hij,j->hi", x, raw)
    # Unknown current gains and unknown magnetic amplitude share one exact scale gauge.
    gain_jacobian = np.zeros((20, 2, 6), dtype=complex)
    gain_jacobian[:, :, :4] = x[train]
    gain_jacobian[:, 0, 4] = predicted[train, 0]
    gain_jacobian[:, 1, 5] = predicted[train, 1]
    gauge = np.r_[-raw, 1., 1.]
    gauge_residual = np.linalg.norm(realify(gain_jacobian) @ gauge)
    singular = np.linalg.svd(realify(gain_jacobian) / np.linalg.norm(realify(gain_jacobian), axis=0), compute_uv=False)
    assert gauge_residual < 1e-10 and singular[-1] < 1e-12
    primary_gain_fixed_rank = int(np.linalg.matrix_rank(realify(gain_jacobian[:, :, [0, 1, 2, 3, 5]])))
    assert primary_gain_fixed_rank == 5
    result = {
        "source": str(SOURCE),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (SOURCE / "Vpinv.csv", SOURCE / "Vsinv.csv")},
        "switching_frequency_Hz": float(f0),
        "training_harmonics": [1, 20],
        "heldout_harmonics": [21, 40],
        "teacher": "full 56-turn IW-only distributed C and 100-kHz COMSOL R/L",
        "magnetic_shape_known_amplitude_fitted": True,
        "joint_rank": rank,
        "joint_scaled_condition": condition,
        "reference_pF": reference.tolist(),
        "exact_magnetic_subtraction_pF": exact.tolist(),
        "joint_alpha": float(raw[0]),
        "joint_capacitance_pF": raw[1:].tolist(),
        "exact_subtraction_max_relative_error": float(np.max(np.abs(exact-reference)/reference)),
        "joint_max_relative_error": float(np.max(np.abs(raw[1:]-reference)/reference)),
        "joint_training_current_error": float(np.linalg.norm(total[train]-predicted[train])/np.linalg.norm(total[train])),
        "joint_heldout_current_error": float(np.linalg.norm(total[20:]-predicted[20:])/np.linalg.norm(total[20:])),
        "unknown_two_current_gains_plus_alpha_jacobian_rank": int(np.linalg.matrix_rank(realify(gain_jacobian))),
        "unknown_two_current_gains_normalized_singular_values": singular.tolist(),
        "primary_current_gain_fixed_rank": primary_gain_fixed_rank,
        "current_gain_scale_gauge_residual": float(gauge_residual),
        "note": "Unknown gains are analyzed by the Jacobian but not fitted; no sensor noise, independent hardware truth, or frequency-dependent magnetic solve.",
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
