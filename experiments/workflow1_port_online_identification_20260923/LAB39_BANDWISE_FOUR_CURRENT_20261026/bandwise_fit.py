"""Fixed-band six-C fits on two saved LAB38 DAB cycles; no new simulation."""
from __future__ import annotations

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

BANDS = {"h1_20": (1, 20), "h1_5": (1, 5), "h6_10": (6, 10),
         "h11_20": (11, 20), "h21_40": (21, 40)}


def norm(x):
    return float(np.linalg.norm(x))


def realify(a):
    return np.r_[a.real.reshape(-1, 6), a.imag.reshape(-1, 6)]


def spectra(data, n, cycle):
    # cycle=0 is 70–80 us; cycle=1 is 60–70 us.
    start = -(cycle + 1) * n - 1
    segment = slice(start, start + n)
    v = np.fft.rfft(data[segment, 1:5], axis=0) / n
    obs = np.fft.rfft(data[segment, 5:9], axis=0)[1:41] / n
    return v, obs


def model(v, f0, dt, l, r, c, a, gport, bases):
    magnetic, full, design, ground = [], [], [], []
    for harmonic in range(1, 41):
        sh = (1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
        vh = v[harmonic]
        magnetic.append(port_y(sh, l, r, np.zeros_like(c), a) @ vh)
        full.append(port_y(sh, l, r, c, a) @ vh)
        ground.append(sh * gport @ vh)
        design.append(np.stack([sh * 1e-12 * bj @ vh for bj in bases], axis=-1))
    return tuple(map(np.asarray, (magnetic, full, ground, design)))


def score(obs, magnetic, pred, first, last):
    sl = slice(first - 1, last)
    return norm(obs[sl] - pred[sl]) / norm(obs[sl] - magnetic[sl])


def main():
    source = SOURCE / "closedloop_80us_5ns_four_current.csv"
    previous = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha == previous["input_sha256"]
    data = np.loadtxt(source, delimiter=",")
    assert data.shape == (16001, 9)
    dt = float(np.median(np.diff(data[:, 0])))
    n = round(10e-6 / dt)
    assert n == 2000
    f0 = 1 / (n * dt)
    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14 * np.eye(58)
    gnode = np.diag(c.sum(axis=1))
    hmap = modal_h(l, a)
    mref = S.T @ hmap.T @ (c - gnode) @ hmap @ S
    mref = (mref + mref.T) / 2
    ref = energy_coordinates(mref) / 1e-12
    gport = hmap.T @ gnode @ hmap
    bases = basis()
    cycles = []
    for cycle in (1, 0):
        v, obs = spectra(data, n, cycle)
        magnetic, full, ground, design = model(v, f0, dt, l, r, c, a, gport, bases)
        cycles.append({"v": v, "obs": obs, "magnetic": magnetic, "full": full,
                       "base": magnetic + ground, "design": design})
    # Reproduce the archived h1–20 fit exactly on the last (70–80 us) cycle.
    last = cycles[1]
    x = realify(last["design"][:20])
    scales = np.linalg.norm(x, axis=0)
    target = last["obs"][:20] - last["base"][:20]
    z = np.linalg.lstsq(x / scales, np.r_[target.real.ravel(), target.imag.ravel()], rcond=None)[0] / scales
    assert np.allclose(energy_coordinates(matrix_from_z(z * 1e-12)) / 1e-12,
                       list(previous["fitted_pF"].values()), atol=1e-8, rtol=0)

    fits = []
    for cycle_idx, train in enumerate(cycles):
        for name, (first, end) in BANDS.items():
            sl = slice(first - 1, end)
            x = realify(train["design"][sl])
            colnorm = np.linalg.norm(x, axis=0)
            target = train["obs"][sl] - train["base"][sl]
            yn = np.r_[target.real.ravel(), target.imag.ravel()]
            zn, _, rank, singular = np.linalg.lstsq(x / colnorm, yn, rcond=None)
            z = zn / colnorm
            mfit = matrix_from_z(z * 1e-12)
            eigen = np.linalg.eigvalsh(mfit) / 1e-12
            coords = energy_coordinates(mfit) / 1e-12
            cross = {}
            for test_idx, test in enumerate(cycles):
                pred = test["base"] + np.einsum("hij,j->hi", test["design"], z)
                cross["60_70us" if test_idx == 0 else "70_80us"] = {
                    key: score(test["obs"], test["magnetic"], pred, lo, hi)
                    for key, (lo, hi) in BANDS.items()
                }
            fits.append({
                "training_cycle": "60_70us" if cycle_idx == 0 else "70_80us",
                "training_band": name, "rank": int(rank),
                "scaled_min_singular": float(singular[-1]),
                "scaled_condition": float(singular[0] / singular[-1]),
                "M_min_eigenvalue_pF": float(eigen[0]),
                "z_pF": z.tolist(),
                "coordinate_pF": dict(zip(("Cx", "Cd1", "Cd2"), map(float, coords))),
                "relative_coordinate_error": dict(zip(("Cx", "Cd1", "Cd2"),
                                                      map(float, np.abs(coords / ref - 1)))),
                "increment_error_by_test_cycle_and_band": cross,
            })
    test = cycles[1]
    heldout_predictions = {}
    for name in ("h1_20", "h11_20", "h21_40"):
        coefficients = next(item["z_pF"] for item in fits
                            if item["training_cycle"] == "60_70us" and item["training_band"] == name)
        heldout_predictions[name] = test["base"] + np.einsum("hij,j->hi", test["design"], coefficients)
    stitched = test["base"].copy()
    for name in ("h1_5", "h6_10", "h11_20", "h21_40"):
        first, end = BANDS[name]
        sl = slice(first - 1, end)
        coefficients = next(item["z_pF"] for item in fits
                            if item["training_cycle"] == "60_70us" and item["training_band"] == name)
        stitched[sl] = test["base"][sl] + np.einsum("hij,j->hi", test["design"][sl], coefficients)
    result = {
        "source_sha256": sha,
        "reference_coordinate_pF": dict(zip(("Cx", "Cd1", "Cd2"), map(float, ref))),
        "adjacent_cycle_relative_difference": {
            "voltage_h1_40": norm(cycles[0]["v"][1:41] - cycles[1]["v"][1:41]) / norm(cycles[1]["v"][1:41]),
            "current_h1_40": norm(cycles[0]["obs"] - cycles[1]["obs"]) / norm(cycles[1]["obs"]),
        },
        "next_cycle_h1_40_increment_error": {
            "single_h1_20_fit": score(test["obs"], test["magnetic"], heldout_predictions["h1_20"], 1, 40),
            "single_h11_20_fit": score(test["obs"], test["magnetic"], heldout_predictions["h11_20"], 1, 40),
            "four_band_stitched_fit": score(test["obs"], test["magnetic"], stitched, 1, 40),
        },
        "method": "Separate unregularized six-C LS fits in fixed harmonic bands on saved cycles only; same oracle magnetic/ground model as LAB38.",
        "caution": "Two adjacent cycles share one operating condition. Band selection is exploratory; low residual and model-dependent coordinates are not independent three-capacitance truth.",
        "fits": fits,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
