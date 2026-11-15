"""Freeze LAB38 six-C coefficients and predict LAB40 currents from new voltages."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "LAB38_FOUR_CURRENT_DAB_20261026"
sys.path.insert(0, str(HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"))
sys.path.insert(0, str(HERE.parent / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import PAIRS, S, basis, energy_coordinates, matrix_from_z, modal_h, port_y  # noqa: E402
from analysis_support import matrices  # noqa: E402


def norm(x):
    return float(np.linalg.norm(x))


def realify(a):
    return np.r_[a.real.reshape(-1, 6), a.imag.reshape(-1, 6)]


def spectrum(path):
    data = np.loadtxt(path, delimiter=",")
    assert data.shape == (16001, 9), data.shape
    dt = float(np.median(np.diff(data[:, 0])))
    assert np.max(np.abs(np.diff(data[:, 0]) - dt)) < 1e-12
    n = round(10e-6 / dt)
    assert n == 2000
    sl = slice(-n - 1, -1)
    v = np.fft.rfft(data[sl, 1:5], axis=0) / n
    i = np.fft.rfft(data[sl, 5:9], axis=0) / n
    return dt, 1/(n*dt), v, i[1:41]


def forward(v, f0, dt, l, r, c, a, gport, bases):
    magnetic, full, ground, design = [], [], [], []
    for harmonic in range(1, 41):
        sh = (1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
        vh = v[harmonic]
        magnetic.append(port_y(sh, l, r, np.zeros_like(c), a) @ vh)
        full.append(port_y(sh, l, r, c, a) @ vh)
        ground.append(sh * gport @ vh)
        design.append(np.stack([sh * 1e-12 * bj @ vh for bj in bases], axis=-1))
    return tuple(map(np.asarray, (magnetic, full, ground, design)))


def score(obs, pred, mag, sl):
    o, p, m = obs[sl], pred[sl], mag[sl]
    return {
        "total_current_relative_error": norm(o-p)/norm(o),
        "increment_relative_error": norm(o-p)/norm(o-m),
        "absolute_spectral_error_A": norm(o-p),
        "observed_total_norm_A": norm(o),
        "observed_increment_norm_A": norm(o-m),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "amp12"
    assert mode in ("amp12", "bus90")
    src = SOURCE / "closedloop_80us_5ns_four_current.csv"
    dst = HERE / f"closedloop_80us_5ns_four_current_{mode}.csv"
    archived = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == archived["input_sha256"]
    dt, f0, old_v, old_i = spectrum(src)
    new_dt, new_f0, new_v, new_i = spectrum(dst)
    assert abs(dt-new_dt) < 1e-12 and abs(f0-new_f0) < 1
    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14*np.eye(58)
    gnode = np.diag(c.sum(axis=1))
    hmap = modal_h(l, a)
    gport = hmap.T @ gnode @ hmap
    mref = S.T @ hmap.T @ (c-gnode) @ hmap @ S
    mref = (mref+mref.T)/2
    zref = np.array([mref[i,j] for i,j in PAIRS])/1e-12
    bases = basis()
    old_mag, old_full, old_ground, old_design = forward(old_v, f0, dt, l, r, c, a, gport, bases)
    x = realify(old_design[:20])
    scales = np.linalg.norm(x, axis=0)
    y = old_i[:20] - old_mag[:20] - old_ground[:20]
    z = np.linalg.lstsq(x/scales, np.r_[y.real.ravel(), y.imag.ravel()], rcond=None)[0]/scales
    assert np.allclose(energy_coordinates(matrix_from_z(z*1e-12))/1e-12,
                       list(archived["fitted_pF"].values()), rtol=0, atol=1e-8)

    # Direct test of the user's no-segmentation option: one vector fitted on
    # all training harmonics, then frozen before the new operating condition.
    x_all = realify(old_design)
    scales_all = np.linalg.norm(x_all, axis=0)
    y_all = old_i - old_mag - old_ground
    z_all = np.linalg.lstsq(x_all/scales_all,
                            np.r_[y_all.real.ravel(), y_all.imag.ravel()],
                            rcond=None)[0]/scales_all

    mag, full, ground, design = forward(new_v, f0, dt, l, r, c, a, gport, bases)
    pred = mag + ground + np.einsum("hij,j->hi", design, z)
    pred_all = mag + ground + np.einsum("hij,j->hi", design, z_all)
    projected = mag + ground + np.einsum("hij,j->hi", design, zref)
    bands = {"h1_20": slice(0,20), "h21_40": slice(20,40), "h1_40": slice(0,40),
             "h11_20": slice(10,20)}
    scores = {name: {"frozen_six_C": score(new_i,pred,mag,sl),
                     "all_band_train_six_C": score(new_i,pred_all,mag,sl),
                     "projected_reference": score(new_i,projected,mag,sl),
                     "full_56turn": score(new_i,full,mag,sl)} for name,sl in bands.items()}
    mode_map = {"primary_CM": [1,1,0,0], "secondary_CM": [0,0,1,1],
                "primary_DM": [.5,-.5,0,0], "secondary_DM": [0,0,.5,-.5]}
    modes = {}
    for band, sl in bands.items():
        modes[band] = {}
        for name, row in mode_map.items():
            weights = np.asarray(row)
            actual = new_i[sl] @ weights
            modes[band][name] = {"actual_norm_A": norm(actual)}
            for label, candidate in (("frozen_six_C", pred),
                                     ("all_band_train_six_C", pred_all),
                                     ("projected_reference", projected),
                                     ("full_56turn", full)):
                predicted = candidate[sl] @ weights
                modes[band][name][label] = {
                    "absolute_error_A": norm(actual-predicted),
                    "relative_error": norm(actual-predicted)/norm(actual),
                }
    rows = []
    for k in range(40):
        rows.append({"harmonic": k+1, "frequency_Hz": (k+1)*f0,
                     "observed_four_current_norm_A": norm(new_i[k]),
                     "frozen_prediction_error_A": norm(new_i[k]-pred[k]),
                     "full_replay_error_A": norm(new_i[k]-full[k]),
                     "voltage_change_from_training_norm_V": norm(new_v[k+1]-old_v[k+1])})
    detail_file = "per_harmonic.csv" if mode == "amp12" else f"per_harmonic_{mode}.csv"
    with (HERE/detail_file).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "source_data_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "new_data_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "training": "LAB38 70–80 us h1–20 only; coefficient vector frozen before LAB40 scoring",
        "new_condition": ("Sine Wave IpRef amplitude 8 to 12" if mode == "amp12"
                          else "secondary DC bus 0.9*Vout, IpRef amplitude stays 8")
                         + "; same closed-loop control, hardware model and 100 kHz carrier",
        "voltage_spectrum_change_h1_40": norm(new_v[1:41]-old_v[1:41])/norm(old_v[1:41]),
        "current_spectrum_change_h1_40": norm(new_i-old_i)/norm(old_i),
        "Cx_from_full_C_crosswinding_sum_pF": float(-c[:29,29:].sum()/1e-12),
        "frozen_z_pF": z.tolist(),
        "all_band_train_z_pF": z_all.tolist(),
        "scores": scores, "modes_by_band": modes,
        "caveat": "New normal reference command; no diagnostic injection. Same 56-turn teacher and oracle R/L/ground, not physical hardware. Independent condition only if measured voltage/current spectra materially change.",
    }
    result_file = "results.json" if mode == "amp12" else f"results_{mode}.json"
    (HERE/result_file).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
