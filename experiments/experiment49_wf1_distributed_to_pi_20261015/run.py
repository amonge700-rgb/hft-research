"""Cross-model WF1 check: distributed COMSOL network -> fixed-DAB data -> 3-C fit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "experiment45_comsol_teacher_validation_20261013" / "results"
FSW = 100_000.0
N = 4096
MAX_HARMONIC = 100  # 10 MHz; only the validated baseline field anchors reach this band
PORTS = np.array([0, 5])
INNER = np.array([1, 2, 3, 6, 7, 8])

# EXP-045 midpoint mapping: each turn potential is the mean of its two end nodes.
A = np.zeros((10, 8))
D = np.zeros((10, 8))
for offset, column in ((0, 0), (5, 4)):
    for turn in range(4):
        A[offset + turn, column + turn] = -1
        A[offset + turn + 1, column + turn] = 1
        D[offset + turn, column + turn] = 0.5
        D[offset + turn + 1, column + turn] = 0.5


def matrix(path: Path) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 9))
    assert values.shape == (8, 8) and np.all(np.isfinite(values)), path
    scale = np.max(np.abs(values))
    assert np.max(np.abs(values - values.T)) / scale < 1e-7, path
    assert np.min(np.linalg.eigvalsh((values + values.T) / 2)) > -scale * 1e-8, path
    return values


def port_admittance(c: np.ndarray, l: np.ndarray, frequency: float) -> np.ndarray:
    omega = 2 * np.pi * frequency
    radius = np.r_[np.full(4, 0.01125), np.full(4, 0.01325)]
    resistance = np.diag(2 * np.pi * radius / (5.8e7 * 0.0005 * 0.001))
    z = resistance + 1j * omega * l
    nodal = A @ np.linalg.solve(z, A.T) + 1j * omega * D @ c @ D.T
    admittance = nodal[np.ix_(PORTS, PORTS)] - nodal[np.ix_(PORTS, INNER)] @ np.linalg.solve(
        nodal[np.ix_(INNER, INNER)], nodal[np.ix_(INNER, PORTS)]
    )
    assert np.max(np.abs(admittance - admittance.T)) < max(np.max(np.abs(admittance)), 1e-20) * 1e-7
    return admittance


def voltage_spectrum(phase_deg: float) -> np.ndarray:
    phase = (np.arange(N) / N - phase_deg / 360) % 1
    ideal = 2.0 * np.where(phase < 0.5, 1.0, -1.0)
    harmonics = np.arange(N // 2 + 1)
    tau = 40e-9 / np.log(9.0)
    return np.fft.rfft(ideal) / (1 + 1j * 2 * np.pi * harmonics * FSW * tau)


def reference(c: np.ndarray, l: np.ndarray, frequency: float) -> tuple[np.ndarray, float]:
    magnetic = port_admittance(np.zeros_like(c), l, frequency)
    difference = port_admittance(c, l, frequency) - magnetic
    equivalent = difference.imag / (2 * np.pi * frequency) * 1e12
    cps = -equivalent[0, 1]
    parameters = np.array([equivalent[0, 0] - cps, equivalent[1, 1] - cps, cps])
    loss_ratio = float(np.linalg.norm(difference.real) / max(np.linalg.norm(difference.imag), 1e-30))
    return parameters, loss_ratio


def regression(c: np.ndarray, l: np.ndarray, phase: float) -> tuple[np.ndarray, np.ndarray]:
    p = voltage_spectrum(0)
    s = voltage_spectrum(phase)
    observations = []
    design = []
    for harmonic in range(1, MAX_HARMONIC + 1):
        f = harmonic * FSW
        w = 2 * np.pi * f
        v = np.array([p[harmonic], s[harmonic]])
        sensor = 1 / (1 + 1j * f / 50e6)
        delta = port_admittance(c, l, f) - port_admittance(np.zeros_like(c), l, f)
        observations.append(sensor * (delta @ v))
        design.append(sensor * 1j * w * 1e-12 * np.array(
            [[v[0], 0, v[0] - v[1]], [0, v[1], v[1] - v[0]]]
        ))
    y = np.concatenate(observations)
    x = np.vstack(design)
    assert np.linalg.matrix_rank(np.r_[x.real, x.imag]) == 3
    return x, y


def main() -> None:
    manifest = json.loads((SOURCE / "verified_dense_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["teacher_count"] == 7
    records = []
    for item in manifest["teachers"]:
        name = item["label"]
        c = matrix(SOURCE / f"{name}_dense2p5" / "C.csv")
        l = matrix(SOURCE / f"{name}_fine" / "L.csv")
        refs = [reference(c, l, f) for f in (100e3, 1e6, 10e6)]
        x, y = regression(c, l, 30)
        fit = np.linalg.lstsq(np.r_[x.real, x.imag], np.r_[y.real, y.imag], rcond=None)[0]
        held_x, held_y = regression(c, l, 60)
        ref = refs[0][0]
        error = np.abs(fit - ref) / np.maximum(np.abs(ref), 1e-30) * 100
        held_error = np.linalg.norm(held_y - held_x @ fit) / np.linalg.norm(held_y)
        record = {"device": name, "Cp_ref_pF": float(ref[0]), "Cs_ref_pF": float(ref[1]),
                  "Cps_ref_pF": float(ref[2]), "Cp_online_pF": float(fit[0]),
                  "Cs_online_pF": float(fit[1]), "Cps_online_pF": float(fit[2]),
                  "Cp_error_pct": float(error[0]), "Cs_error_pct": float(error[1]),
                  "Cps_error_pct": float(error[2]), "heldout_cap_current_error_pct": float(held_error * 100),
                  "ref_1MHz_pF": refs[1][0].tolist(), "ref_10MHz_pF": refs[2][0].tolist(),
                  "reference_loss_ratio_100k": refs[0][1],
                  "passed": bool(np.all(ref > 0) and np.all(error <= 10))}
        records.append(record)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    with (output / "devices.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = [key for key in records[0] if key not in ("ref_1MHz_pF", "ref_10MHz_pF")]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in records)
    summary = {"experiment": "EXP-049", "device_count": len(records),
               "all_three_cap_passed": all(row["passed"] for row in records),
               "max_error_pct": {key: max(row[key] for row in records) for key in
                                 ("Cp_error_pct", "Cs_error_pct", "Cps_error_pct")},
               "records": records,
               "scope": "Noiseless distributed-network circuit simulation; exact magnetic and sensor background; no hardware"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
