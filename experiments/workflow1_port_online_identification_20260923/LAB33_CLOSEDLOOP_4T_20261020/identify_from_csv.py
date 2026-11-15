"""Identify Cp, Cs, Cps from one synchronized, uniformly sampled DAB cycle.

Input CSV columns: time_s,vp_V,vs_V,ip_A,is_A. This estimator reads only
the COMSOL magnetic R/L, not the full capacitance matrix or reference labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import SOURCE, chain, solve


def magnetic_network() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    l = np.loadtxt(SOURCE / "LAB30_L56_100KHZ_20261020.csv", delimiter=",")
    r = np.loadtxt(SOURCE / "LAB30_R56_100KHZ_20261020.csv", delimiter=",")
    assert l.shape == r.shape == (56, 56)
    graph = np.zeros((58, 56))
    for k in range(56):
        start = k if k < 28 else k + 1
        graph[start, k], graph[start + 1, k] = -1, 1
    return l, r, graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("waveform", type=Path)
    parser.add_argument("--output", type=Path, default=Path("waveform_result.json"))
    args = parser.parse_args()
    data = np.genfromtxt(args.waveform, delimiter=",", names=True)
    required = ("time_s", "vp_V", "vs_V", "ip_A", "is_A")
    assert data.dtype.names == required and len(data) >= 80
    table = np.column_stack([data[name] for name in required])
    assert np.isfinite(table).all()
    t = table[:, 0]
    dt = np.diff(t)
    assert (dt > 0).all() and np.max(np.abs(dt / np.median(dt) - 1)) < 1e-5
    n = len(t)
    f0 = 1 / (n * np.median(dt))
    vf = np.fft.rfft(table[:, 1:3], axis=0) / n
    current = np.fft.rfft(table[:, 3:5], axis=0) / n
    l, r, graph = magnetic_network()
    x = []
    for h in range(1, 41):
        f = h * f0
        im = chain.admittance(l, r, np.zeros((58, 58)), graph, f) @ vf[h]
        v1, v2 = vf[h]
        cap = 1j * 2 * np.pi * f * 1e-12
        x.append([[im[0], cap*v1, 0, cap*(v1-v2)],
                  [im[1], 0, cap*v2, cap*(v2-v1)]])
    x = np.asarray(x)
    beta, rank, condition = solve(x[:20], current[1:21])
    pred = np.einsum("hij,j->hi", x, beta)
    result = {
        "input": str(args.waveform.resolve()),
        "input_sha256": hashlib.sha256(args.waveform.read_bytes()).hexdigest(),
        "frequency_Hz": float(f0),
        "samples": n,
        "fit_harmonics": [1, 20],
        "heldout_harmonics": [21, 40],
        "rank": rank,
        "scaled_condition": condition,
        "magnetic_amplitude": float(beta[0]),
        "three_capacitances_pF": beta[1:].tolist(),
        "fit_total_current_error": float(np.linalg.norm(current[1:21]-pred[:20])/np.linalg.norm(current[1:21])),
        "heldout_total_current_error": float(np.linalg.norm(current[21:41]-pred[20:])/np.linalg.norm(current[21:41])),
        "warning": "One-cycle FFT assumes near-periodic data; current gain must be calibrated for absolute pF.",
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
