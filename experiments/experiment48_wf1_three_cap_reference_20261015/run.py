"""Fixed-DAB structural test for the classic two-port three-capacitance model.

The generator stamps magnetic and capacitive branches separately. The inverse
uses measured port-voltage derivatives after an exactly known magnetic/sensor
background is removed. This is a favorable same-model test, not hardware proof.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRUE_CAP_PF = np.array([5.31, 215.59, 28.36])  # Cp, Cs, Cps; Liu prototype 1
TRUE_GROUND_PF = np.array([8.0, 12.0])  # deliberately uncalibrated parallel paths
FSW_HZ = 100_000.0
SAMPLE_HZ = 409_600_000.0
SAMPLES = 4096
SEED = 20261015


def filtered_square(phase_deg: float, amplitude_v: float, omega: np.ndarray) -> np.ndarray:
    phase = (np.arange(SAMPLES) / SAMPLES - phase_deg / 360.0) % 1.0
    ideal = amplitude_v * np.where(phase < 0.5, 1.0, -1.0)
    tau_edge = 40e-9 / np.log(9.0)  # 10%-90% edge of a first-order step
    return np.fft.irfft(np.fft.rfft(ideal) / (1.0 + 1j * omega * tau_edge), n=SAMPLES)


def main() -> None:
    frequency = np.fft.rfftfreq(SAMPLES, 1.0 / SAMPLE_HZ)
    omega = 2.0 * np.pi * frequency
    sensor = 1.0 / (1.0 + 1j * frequency / 50e6)
    v1 = filtered_square(0.0, 100.0, omega)
    v2 = filtered_square(30.0, 400.0, omega)
    v1f, v2f = np.fft.rfft(v1), np.fft.rfft(v2)

    def measured_derivative(vf: np.ndarray) -> np.ndarray:
        return np.fft.irfft(1j * omega * vf * sensor, n=SAMPLES)

    dv1, dv2 = measured_derivative(v1f), measured_derivative(v2f)
    zero = np.zeros(SAMPLES)
    design = 1e-12 * np.column_stack(
        [
            np.r_[dv1, zero],
            np.r_[zero, dv2],
            np.r_[dv1 - dv2, dv2 - dv1],
        ]
    )
    # A parallel path to the same reference produces exactly the Cp/Cs columns.
    ground = design[:, :2].copy()

    # Independent branch stamping for the magnetic part of the teacher current.
    n, ls, rs, lm, rm = 4.0, 96e-6, 0.08, 94.5e-3, 1e9
    branch = np.zeros_like(v1f, dtype=complex)
    magnetizing = np.zeros_like(v1f, dtype=complex)
    branch[1:] = (n * v1f[1:] - v2f[1:]) / (rs + 1j * omega[1:] * ls)
    magnetizing[1:] = v1f[1:] * (1.0 / rm + 1.0 / (1j * omega[1:] * lm))
    magnetic = np.r_[
        np.fft.irfft((n * branch + magnetizing) * sensor, n=SAMPLES),
        np.fft.irfft(-branch * sensor, n=SAMPLES),
    ]
    measured = magnetic + design @ TRUE_CAP_PF + ground @ TRUE_GROUND_PF
    residual_current = measured - magnetic

    known_ground = np.linalg.lstsq(
        design, residual_current - ground @ TRUE_GROUND_PF, rcond=None
    )[0]
    ignored_ground = np.linalg.lstsq(design, residual_current, rcond=None)[0]
    augmented = np.column_stack([design, ground])
    q, _ = np.linalg.qr(ground, mode="reduced")
    conditional = design - q @ (q.T @ design)

    def spectrum(a: np.ndarray) -> list[float]:
        return np.linalg.svd(a, compute_uv=False).tolist()

    singular = spectrum(design)
    augmented_singular = spectrum(augmented)
    conditional_singular = spectrum(conditional)
    rank = lambda values: int(np.sum(np.asarray(values) > max(values) * 1e-9))
    assert rank(singular) == 3
    assert rank(augmented_singular) == 3
    assert rank(conditional_singular) == 1
    assert np.max(np.abs(known_ground - TRUE_CAP_PF)) < 1e-7
    assert np.max(np.abs(ignored_ground - (TRUE_CAP_PF + np.r_[TRUE_GROUND_PF, 0]))) < 1e-7

    # Noise is averaged over 32 repetitions of the same operating period.
    rng = np.random.default_rng(SEED)
    rows = []
    for trial in range(200):
        noisy = residual_current + rng.normal(0.0, 0.002 / np.sqrt(32), residual_current.size)
        fit = np.linalg.lstsq(design, noisy - ground @ TRUE_GROUND_PF, rcond=None)[0]
        rows.append({"trial": trial, **{name: float(value) for name, value in zip(("Cp_pF", "Cs_pF", "Cps_pF"), fit)}})

    estimates = np.array([[row[name] for name in ("Cp_pF", "Cs_pF", "Cps_pF")] for row in rows])
    p95_error = np.percentile(np.abs((estimates - TRUE_CAP_PF) / TRUE_CAP_PF) * 100, 95, axis=0)
    summary = {
        "question": "Can one fixed DAB waveform separate Cp,Cs,Cps if port-to-reference shunts are unknown?",
        "truth_pF": TRUE_CAP_PF.tolist(),
        "unknown_ground_pF": TRUE_GROUND_PF.tolist(),
        "known_ground_fit_pF": known_ground.tolist(),
        "ignored_ground_fit_pF": ignored_ground.tolist(),
        "rank_three_target": rank(singular),
        "rank_five_with_ground": rank(augmented_singular),
        "rank_target_after_ground_projection": rank(conditional_singular),
        "target_singular_A_per_pF": singular,
        "conditional_singular_A_per_pF": conditional_singular,
        "null_vectors_order_Cp_Cs_Cps_Cgp_Cgs": [[1, 0, 0, -1, 0], [0, 1, 0, 0, -1]],
        "calibrated_noise_p95_relative_error_percent": p95_error.tolist(),
        "noise_A_per_sample": 0.002,
        "averaged_periods": 32,
        "simulated_trials": len(rows),
        "status": "same-model structural result only; no physical or four-path validation",
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
