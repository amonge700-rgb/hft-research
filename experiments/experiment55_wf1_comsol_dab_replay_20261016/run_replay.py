"""EXP-055: measured-by-simulator DAB voltage -> 8-turn COMSOL network -> 3-C fit."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EXP = Path(r"D:\高频变压器\hft-worktrees\experiments\experiments")
BASE = EXP / "experiment49_wf1_distributed_to_pi_20261015" / "run.py"
spec = importlib.util.spec_from_file_location("exp49_network", BASE)
assert spec and spec.loader
network = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network)
TEACHERS = EXP / "experiment45_comsol_teacher_validation_20261013" / "results"
N = 8192
FMAX = 10e6  # Baseline field/circuit anchors end here; no 80 MHz claim.
FITMAX = 5e6


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rising_times(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    k = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    return t[k] - v[k] * (t[k + 1] - t[k]) / (v[k + 1] - v[k])


def voltage_window() -> tuple[np.ndarray, float, dict]:
    a = np.loadtxt(HERE / "Vpinv.csv", delimiter=",")
    b = np.loadtxt(HERE / "Vsinv.csv", delimiter=",")
    assert a.shape == b.shape and np.allclose(a[:, 0], b[:, 0], rtol=0, atol=1e-15)
    t, p, s = a[:, 0], a[:, 1], b[:, 1]
    assert np.all(np.diff(t) > 0)
    edges = rising_times(t, p)
    assert len(edges) >= 4
    t0, t1 = edges[-2:]
    period = t1 - t0
    f0 = 1 / period
    phase = np.arange(N) / N
    v = np.column_stack((np.interp(t0 + phase * period, t, p),
                         np.interp(t0 + phase * period, t, s)))
    # Adjacent-cycle mismatch is disclosed, not used to tune the estimator.
    prev_period = edges[-2] - edges[-3]
    previous = np.column_stack((np.interp(edges[-3] + phase * prev_period, t, p),
                                np.interp(edges[-3] + phase * prev_period, t, s)))
    mismatch = np.linalg.norm(v - previous) / np.linalg.norm(v)
    info = {"window_start_s": float(t0), "window_end_s": float(t1),
            "frequency_Hz": float(f0), "adjacent_cycle_rms_mismatch": float(mismatch),
            "positive_edge_count": len(edges), "sample_count": N,
            "voltage_peak_V": np.max(np.abs(v), axis=0).tolist()}
    return np.fft.rfft(v, axis=0) / N, f0, info


def fit_device(c: np.ndarray, l: np.ndarray, vfft: np.ndarray, f0: float) -> dict:
    frequencies = np.arange(1, min(int(FMAX / f0), len(vfft) - 1) + 1) * f0
    xrows, full_currents, mag_currents = [], [], []
    for h, f in enumerate(frequencies, start=1):
        v = vfft[h]
        full_currents.append(network.port_admittance(c, l, f) @ v)
        # Estimator background: declared known L/R model; no C or 3-C label is read.
        mag_currents.append(network.port_admittance(np.zeros((8, 8)), l, f) @ v)
        xrows.append(1j * 2 * np.pi * f * 1e-12 * np.array(
            [[v[0], 0, v[0] - v[1]], [0, v[1], v[1] - v[0]]]
        ))
    x = np.stack(xrows)
    yfull = np.stack(full_currents)
    ymag = np.stack(mag_currents)
    train = frequencies <= FITMAX
    test = ~train
    assert train.sum() >= 3 and test.sum() >= 3
    design = np.concatenate((x[train].real.reshape(-1, 3),
                             x[train].imag.reshape(-1, 3)))
    target = yfull[train] - ymag[train]
    observed = np.r_[target.real.ravel(), target.imag.ravel()]
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design))
    estimate = np.linalg.lstsq(design, observed, rcond=None)[0]
    cap_truth = yfull - ymag
    cap_fit = np.einsum("hij,j->hi", x, estimate)
    ref = network.reference(c, l, 100e3)[0]
    error = np.abs(estimate - ref) / np.maximum(np.abs(ref), 1e-30)
    residual = np.linalg.norm(cap_truth[test] - cap_fit[test]) / np.linalg.norm(cap_truth[test])
    total_residual = np.linalg.norm(yfull[test] - ymag[test] - cap_fit[test]) / np.linalg.norm(yfull[test])
    return {"Cp_ref_pF": float(ref[0]), "Cs_ref_pF": float(ref[1]), "Cps_ref_pF": float(ref[2]),
            "Cp_fit_pF": float(estimate[0]), "Cs_fit_pF": float(estimate[1]),
            "Cps_fit_pF": float(estimate[2]), "relative_errors": error.tolist(),
            "rank": rank, "singular_values": singular.tolist(),
            "condition_number": float(singular[0] / singular[-1]),
            "heldout_cap_current_relative_error": float(residual),
            "heldout_total_current_relative_error": float(total_residual),
            "train_harmonics": int(train.sum()), "heldout_harmonics": int(test.sum())}


def main() -> None:
    vfft, f0, window = voltage_window()
    manifest = json.loads((TEACHERS / "verified_dense_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["teacher_count"] == 7
    rows = []
    for item in manifest["teachers"]:
        name = item["label"]
        c = network.matrix(TEACHERS / f"{name}_dense2p5" / "C.csv")
        l = network.matrix(TEACHERS / f"{name}_fine" / "L.csv")
        row = {"device": name, **fit_device(c, l, vfft, f0)}
        rows.append(row)
        print(name, "errors_pct", np.round(100 * np.array(row["relative_errors"]), 4),
              "rank", row["rank"], "heldout_cap_pct", round(100 * row["heldout_cap_current_relative_error"], 4))
    summary = {"scope": "one-way boundary-voltage replay, not closed-loop DAB/COMSOL co-simulation",
               "input": "archived EXP-054 R21a voltage sensors, 80 us run; selected final complete primary cycle",
               "waveform_sha256": {n: sha(HERE / f"{n}.csv") for n in ("Vpinv", "Vsinv")},
               "teacher_manifest_sha256": sha(TEACHERS / "verified_dense_manifest.json"),
               "window": window, "fit_band_Hz": [f0, FITMAX],
               "heldout_band_Hz": [FITMAX, FMAX],
               "known_background": "exact L/R and port termination, no C label or reference in estimator",
               "baseline_field_anchor_only": True,
               "records": rows}
    (HERE / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["device", "Cp_ref_pF", "Cs_ref_pF", "Cps_ref_pF", "Cp_fit_pF", "Cs_fit_pF",
                  "Cps_fit_pF", "rank", "condition_number", "heldout_cap_current_relative_error",
                  "heldout_total_current_relative_error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    print("WINDOW", json.dumps(window))
    print("ALL_FIT_10PCT", all(max(r["relative_errors"]) <= 0.1 for r in rows))


if __name__ == "__main__":
    main()
