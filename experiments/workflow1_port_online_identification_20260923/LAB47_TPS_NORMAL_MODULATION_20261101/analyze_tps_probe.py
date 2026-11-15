"""One-point TPS feasibility and same-definition six-column SPS comparison."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF1 = HERE.parent
sys.path.insert(0, str(WF1 / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import T, basis  # noqa: E402

SPS = WF1 / "LAB43_CM_POWER_CONDITION_20261028" / "closedloop_80us_5ns_four_current_power2.csv"
TPS = HERE / "tps_probe_80us.csv"
N = 2000
F0 = 100_000.0
B = basis()


def waveform(path: Path) -> dict:
    x = np.loadtxt(path, delimiter=",")
    assert x.shape == (16001, 9) and np.all(np.isfinite(x))
    t, v, i = x[:, 0], x[:, 1:5], x[:, 5:9]
    dt = float(np.median(np.diff(t)))
    assert abs(dt - 5e-9) < 1e-12
    assert np.max(np.abs(np.diff(t) - dt)) < 1e-12
    last = x[-N - 1 : -1]
    previous = x[-2 * N - 1 : -N - 1]
    drift = np.linalg.norm(last[:, 1:] - previous[:, 1:], axis=0) / np.linalg.norm(last[:, 1:], axis=0)
    modes = last[:, 1:5] @ T.T
    vh = np.fft.rfft(last[:, 1:5], axis=0) / N
    j = []
    for h in range(1, 21):
        sh = (1 - np.exp(-2j * np.pi * h * F0 * dt)) / dt
        j.append(np.stack([sh * 1e-12 * bj @ vh[h] for bj in B], axis=-1))
    j = np.asarray(j)
    design = np.vstack([j.real.reshape(-1, 6), j.imag.reshape(-1, 6)])
    sv = np.linalg.svd(design, compute_uv=False)
    colnorm = np.linalg.norm(design, axis=0)
    sv_scaled = np.linalg.svd(design / colnorm, compute_uv=False)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sample_interval_s": dt,
        "max_adjacent_cycle_drift": float(np.max(drift)),
        "primary_power_W": float(np.mean(last[:, 1] * last[:, 5] + last[:, 2] * last[:, 6])),
        "secondary_power_W": float(np.mean(last[:, 3] * last[:, 7] + last[:, 4] * last[:, 8])),
        "current_rms_A": np.sqrt(np.mean(last[:, 5:9] ** 2, axis=0)).tolist(),
        "mode_rms_V": np.sqrt(np.mean(modes**2, axis=0)).tolist(),
        "design_rank": int(np.linalg.matrix_rank(design)),
        "singular_values_A_per_pF": sv.tolist(),
        "smallest_Fisher_eigenvalue_A2_per_pF2": float(sv[-1] ** 2),
        "condition_number": float(sv[0] / sv[-1]),
        "column_normalized_singular_values": sv_scaled.tolist(),
        "column_normalized_condition_number": float(sv_scaled[0] / sv_scaled[-1]),
    }


def gate_check(path: Path) -> dict:
    x = np.loadtxt(path, delimiter=",")
    assert x.shape[1] == 5 and np.all(np.isfinite(x))
    sample = x[(x[:, 0] >= 70e-6) & (x[:, 0] < 80e-6)]
    gate = sample[:, 1:] > 10.0
    both_on = np.mean(gate[:, [0, 2]] & gate[:, [1, 3]], axis=0)
    both_off = np.mean(~gate[:, [0, 2]] & ~gate[:, [1, 3]], axis=0)
    rising = []
    for col in (0, 2):
        idx = np.flatnonzero(np.diff(gate[:, col].astype(int)) == 1)
        rising.append(sample[idx + 1, 0].tolist())
    return {
        "samples_in_last_cycle": int(sample.shape[0]),
        "gate_levels_V": sorted(set(x[:, 1:].ravel().tolist())),
        "both_on_fraction_by_leg": both_on.tolist(),
        "both_off_fraction_by_leg": both_off.tolist(),
        "leg_rising_times_s": rising,
    }


def main() -> None:
    sps = waveform(SPS)
    tps = waveform(TPS)
    gp = gate_check(HERE / "tps_gate_primary.csv")
    gs = gate_check(HERE / "tps_gate_secondary.csv")
    results = {
        "source": "LAB38/43 saved SPS and LAB47 actual TPS four-terminal simulations",
        "status": "exploratory TPS point; not yet power-matched or held-out validated",
        "inner_leg_delay_s": 1e-6,
        "fixed_background_Fisher": True,
        "equal_noise_weighting": True,
        "sps": sps,
        "tps": tps,
        "tps_primary_gates": gp,
        "tps_secondary_gates": gs,
        "power_ratio_tps_over_sps": tps["primary_power_W"] / sps["primary_power_W"],
        "sigma6_ratio_tps_over_sps": tps["singular_values_A_per_pF"][-1] / sps["singular_values_A_per_pF"][-1],
        "column_scaled_sigma6_ratio_tps_over_sps": tps["column_normalized_singular_values"][-1] / sps["column_normalized_singular_values"][-1],
    }
    (HERE / "tps_probe_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
