"""EXP-050: joint current-gain/three-capacitance fit on one natural DAB period."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment49_wf1_distributed_to_pi_20261015"))
import run as base  # noqa: E402 - reuse the frozen COMSOL network and waveform functions


TRUE_GAINS = np.array([1.001, 0.999])
NOISE_A = 0.002 / np.sqrt(64)
TRIALS = 20


def data(c: np.ndarray, l: np.ndarray, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, s = base.voltage_spectrum(0), base.voltage_spectrum(phase)
    magnetic, design, teacher = [], [], []
    for harmonic in range(1, base.MAX_HARMONIC + 1):
        f = harmonic * base.FSW
        v = np.array([p[harmonic], s[harmonic]])
        sensor = 1 / (1 + 1j * f / 50e6)
        ym = base.port_admittance(np.zeros_like(c), l, f)
        yf = base.port_admittance(c, l, f)
        magnetic.append(sensor * ym @ v)
        teacher.append(sensor * yf @ v)
        design.append(sensor * 1j * 2 * np.pi * f * 1e-12 * np.array(
            [[v[0], 0, v[0] - v[1]], [0, v[1], v[1] - v[0]]]
        ))
    return np.concatenate(magnetic), np.vstack(design), np.concatenate(teacher)


def real_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.r_[x.real, x.imag], np.r_[y.real, y.imag], rcond=None)[0]


def joint_fit(observed: np.ndarray, magnetic: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gains = np.ones(2)
    channel = np.arange(len(observed)) % 2
    theta = np.zeros(3)
    for _ in range(40):
        theta = real_fit(design, observed / gains[channel] - magnetic)
        expected = magnetic + design @ theta
        next_gains = np.array([
            np.vdot(expected[channel == q], observed[channel == q]).real
            / np.vdot(expected[channel == q], expected[channel == q]).real
            for q in range(2)
        ])
        assert np.all(np.isfinite(next_gains)) and np.all(next_gains > 0)
        if np.max(np.abs(next_gains - gains)) < 1e-12:
            gains = next_gains
            break
        gains = next_gains
    theta = real_fit(design, observed / gains[channel] - magnetic)
    return theta, gains


def noise_spectrum(rng: np.random.Generator) -> np.ndarray:
    samples = rng.normal(0, NOISE_A, (2, base.N))
    return np.fft.rfft(samples, axis=1)[:, 1 : base.MAX_HARMONIC + 1].T.reshape(-1)


def main() -> None:
    manifest = json.loads((base.SOURCE / "verified_dense_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["teacher_count"] == 7
    rng = np.random.default_rng(20261015)
    rows = []
    channel = np.arange(2 * base.MAX_HARMONIC) % 2
    for item in manifest["teachers"]:
        name = item["label"]
        c = base.matrix(base.SOURCE / f"{name}_dense2p5" / "C.csv")
        l = base.matrix(base.SOURCE / f"{name}_fine" / "L.csv")
        reference, _ = base.reference(c, l, 100e3)
        magnetic, design, teacher = data(c, l, 30)
        held_mag, held_design, held_teacher = data(c, l, 60)
        control = real_fit(design, teacher - magnetic)
        assert np.max(np.abs((control - reference) / reference)) < 0.001
        for trial in range(TRIALS):
            observed = TRUE_GAINS[channel] * teacher + noise_spectrum(rng)
            naive = real_fit(design, observed - magnetic)
            fit, gains = joint_fit(observed, magnetic, design)
            error = np.abs((fit - reference) / reference) * 100
            naive_error = np.abs((naive - reference) / reference) * 100
            held_pred = held_mag + held_design @ fit
            held_error = np.linalg.norm(held_teacher - held_pred) / np.linalg.norm(held_teacher - held_mag) * 100
            rows.append({"device": name, "trial": trial,
                         **{f"{key}_reference_pF": float(value) for key, value in zip(("Cp", "Cs", "Cps"), reference)},
                         **{f"{key}_online_pF": float(value) for key, value in zip(("Cp", "Cs", "Cps"), fit)},
                         **{f"{key}_error_pct": float(value) for key, value in zip(("Cp", "Cs", "Cps"), error)},
                         **{f"{key}_naive_error_pct": float(value) for key, value in zip(("Cp", "Cs", "Cps"), naive_error)},
                         "gain_p_est": float(gains[0]), "gain_s_est": float(gains[1]),
                         "heldout_cap_current_error_pct": float(held_error)})
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    with (output / "trials.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    p95 = lambda subset, key: float(np.percentile([row[key] for row in subset], 95))
    names = ("Cp", "Cs", "Cps")
    by_device = {item["label"]: {name: p95([r for r in rows if r["device"] == item["label"]], f"{name}_error_pct")
                                 for name in names} for item in manifest["teachers"]}
    summary = {"experiment": "EXP-050", "trials": len(rows), "noise_after_64_period_mean_A": NOISE_A,
               "true_gains": TRUE_GAINS.tolist(),
               "joint_p95_error_pct": {name: p95(rows, f"{name}_error_pct") for name in names},
               "naive_p95_error_pct": {name: p95(rows, f"{name}_naive_error_pct") for name in names},
               "by_device_joint_p95_error_pct": by_device,
               "gain_max_absolute_error": [max(abs(r["gain_p_est"] - TRUE_GAINS[0]) for r in rows),
                                           max(abs(r["gain_s_est"] - TRUE_GAINS[1]) for r in rows)],
               "heldout_cap_current_error_p95_pct": p95(rows, "heldout_cap_current_error_pct"),
               "three_cap_passed": all(max(device.values()) <= 10 for device in by_device.values()),
               "scope": "2 V linear circuit teacher; exact magnetics/timing/sensor; fixed gain and Gaussian current noise only"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
