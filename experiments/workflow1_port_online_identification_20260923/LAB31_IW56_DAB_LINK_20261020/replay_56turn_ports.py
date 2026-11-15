"""One-way replay of archived MathWorks DAB bridge voltages through the IW56 field matrices.

This is a chain check, not closed-loop DAB validation or an independent parameter truth test.
The 100-kHz COMSOL R/L are held constant at all harmonics as an explicit approximation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
EXP55 = ROOT.parents[1] / "experiment55_wf1_comsol_dab_replay_20261016"
PORT = np.array([0, 29])
INNER = np.array([k for k in range(58) if k not in (0, 28, 29, 57)])
N = 8192
FMAX = 10e6
FITMAX = 5e6


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rise_times(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    k = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    return t[k] - v[k] * (t[k + 1] - t[k]) / (v[k + 1] - v[k])


def voltage_window():
    p = np.loadtxt(EXP55 / "Vpinv.csv", delimiter=",")
    s = np.loadtxt(EXP55 / "Vsinv.csv", delimiter=",")
    assert p.shape == s.shape and np.allclose(p[:, 0], s[:, 0], atol=1e-15, rtol=0)
    t = p[:, 0]
    edges = rise_times(t, p[:, 1])
    assert len(edges) >= 4
    t0, t1 = edges[-2:]
    period = t1 - t0
    times = t0 + np.arange(N) * period / N
    v = np.column_stack((np.interp(times, t, p[:, 1]), np.interp(times, t, s[:, 1])))
    return times, v, np.fft.rfft(v, axis=0) / N, 1 / period


def matrices():
    l = np.loadtxt(PARENT / "LAB30_L56_100KHZ_20261020.csv", delimiter=",")
    r = np.loadtxt(PARENT / "LAB30_R56_100KHZ_20261020.csv", delimiter=",")
    c = np.loadtxt(PARENT / "LAB29_CNODE_IW56_20261020.csv", delimiter=",")
    assert l.shape == r.shape == (56, 56) and c.shape == (58, 58)
    assert np.linalg.eigvalsh((l+l.T)/2).min() > 0
    assert np.linalg.eigvalsh((r+r.T)/2).min() > 0
    a = np.zeros((58, 56))
    for k in range(56):
        base = 0 if k < 28 else 29
        turn = k if k < 28 else k - 28
        a[base+turn, k] = -1
        a[base+turn+1, k] = 1
    return l, r, c, a


def admittance(l, r, c, a, f):
    omega = 2*np.pi*f
    z = r + 1j*omega*l
    nodal = a @ np.linalg.solve(z, a.T) + 1j*omega*c
    y = nodal[np.ix_(PORT, PORT)] - nodal[np.ix_(PORT, INNER)] @ np.linalg.solve(
        nodal[np.ix_(INNER, INNER)], nodal[np.ix_(INNER, PORT)])
    assert np.linalg.norm(y-y.T) / np.linalg.norm(y) < 1e-6
    return y


def main():
    t, voltages, vf, f0 = voltage_window()
    l, r, c, a = matrices()
    magnetic_only = np.zeros_like(c)
    cap = np.zeros_like(vf, dtype=complex)
    total = np.zeros_like(vf, dtype=complex)
    design = []
    frequencies = []
    y100 = admittance(l, r, c, a, 100e3)
    y100_mag = admittance(l, r, magnetic_only, a, 100e3)
    ceq = (y100-y100_mag).imag/(2*np.pi*100e3)*1e12
    cps = -ceq[0, 1]
    ref = np.array([ceq[0, 0]-cps, ceq[1, 1]-cps, cps])
    effective_vs_frequency = []
    for frequency in (70e3, 100e3, 300e3, 500e3, 1e6, 2e6, 5e6, 10e6):
        difference = admittance(l, r, c, a, frequency) - admittance(l, r, magnetic_only, a, frequency)
        matrix = difference.imag/(2*np.pi*frequency)*1e12
        cross = -matrix[0, 1]
        effective_vs_frequency.append({"frequency_Hz": frequency,
                                       "Cp_pF": float(matrix[0, 0]-cross),
                                       "Cs_pF": float(matrix[1, 1]-cross),
                                       "Cps_pF": float(cross),
                                       "loss_to_reactive_ratio": float(np.linalg.norm(difference.real)/max(np.linalg.norm(difference.imag), 1e-30))})
    hmax = min(int(FMAX/f0), len(vf)-1)
    for h in range(1, hmax+1):
        f = h*f0
        y = admittance(l, r, c, a, f)
        ym = admittance(l, r, magnetic_only, a, f)
        total[h] = y @ vf[h]
        cap[h] = (y-ym) @ vf[h]
        v1, v2 = vf[h]
        design.append(1j*2*np.pi*f*1e-12*np.array(
            [[v1, 0, v1-v2], [0, v2, v2-v1]]))
        frequencies.append(f)
    x = np.stack(design)
    f = np.array(frequencies)
    train, held = f <= FITMAX, f > FITMAX
    target = cap[1:hmax+1]
    xx = np.r_[x[train].real.reshape(-1, 3), x[train].imag.reshape(-1, 3)]
    yy = np.r_[target[train].real.ravel(), target[train].imag.ravel()]
    estimate = np.linalg.lstsq(xx, yy, rcond=None)[0]
    singular = np.linalg.svd(xx, compute_uv=False)
    predicted = np.einsum("hij,j->hi", x, estimate)
    held_error = np.linalg.norm(target[held]-predicted[held])/np.linalg.norm(target[held])
    relative_error = np.abs(estimate-ref)/np.maximum(np.abs(ref), 1e-30)
    # Reconstruct only the non-DC partial port current, with the same FFT normalization.
    port_current = np.fft.irfft(total*N, n=N, axis=0)
    np.savetxt(ROOT / "one_way_56turn_ports.csv", np.column_stack((t, voltages, port_current)),
               delimiter=",", header="time_s,vp_V,vs_V,ip_A,is_A", comments="")
    result = {
        "status": "one_way_replay_only",
        "source_voltage_sha256": {p.name: sha(p) for p in (EXP55/"Vpinv.csv", EXP55/"Vsinv.csv")},
        "source_L_sha256": sha(PARENT/"LAB30_L56_100KHZ_20261020.csv"),
        "source_R_sha256": sha(PARENT/"LAB30_R56_100KHZ_20261020.csv"),
        "source_C_sha256": sha(PARENT/"LAB29_CNODE_IW56_20261020.csv"),
        "COMSOL_magnetic_frequency_Hz": 100000,
        "magnetic_frequency_extrapolation": True,
        "frequency_Hz": f0,
        "harmonics": hmax,
        "fit_harmonics": int(train.sum()),
        "heldout_harmonics": int(held.sum()),
        "rank": int(np.linalg.matrix_rank(xx)),
        "condition_number": float(singular[0]/singular[-1]),
        "three_C_reference_pF": ref.tolist(),
        "effective_three_C_vs_frequency": effective_vs_frequency,
        "three_C_fit_pF": estimate.tolist(),
        "relative_errors": relative_error.tolist(),
        "heldout_cap_current_relative_error": float(held_error),
        "port_current_peak_A": np.max(np.abs(port_current), axis=0).tolist(),
        "note": "Reference uses same field network at 100 kHz; not independent hardware truth.",
    }
    (ROOT / "one_way_56turn_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WF1_LAB31_REPLAY", json.dumps(result))


if __name__ == "__main__":
    main()
