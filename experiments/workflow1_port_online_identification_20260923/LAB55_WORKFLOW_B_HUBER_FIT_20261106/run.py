"""Compare complex-residual Huber IRLS with the existing seven-parameter LS."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
spec = importlib.util.spec_from_file_location("lab53_run", WF/"LAB53_WORKFLOW_B_GAMMA_M_20261106/run.py")
assert spec and spec.loader
lab53 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab53)
lab52 = lab53.lab52

MULTIPLIERS = (0.5, 1., 2., 4., 8., float("inf"))
FOLDS = (np.arange(0, 5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20))


def fit(rec, hs, multiplier):
    x_complex = np.concatenate([rec["design"][hs], rec["mag"][hs, :, None]], axis=2).reshape(-1, 7)
    y_complex = (rec["obs"][hs]-rec["mag"][hs]-rec["ground"][hs]).ravel()
    x = np.r_[x_complex.real, x_complex.imag]
    y = np.r_[y_complex.real, y_complex.imag]
    col = np.linalg.norm(x, axis=0)
    xs = x/col
    beta = np.linalg.lstsq(xs, y, rcond=None)[0]
    baseline = beta/col
    baseline_res = y_complex-x_complex@baseline
    delta = multiplier * np.median(np.abs(baseline_res))
    if not np.isfinite(delta):
        return baseline, {"iterations": 0, "delta_A": None,
                          "weight_min": 1., "downweighted_groups": 0, "converged": True}
    assert delta > 0
    converged = False
    for iteration in range(1, 1001):
        residual = y_complex-x_complex@(beta/col)
        mag = np.abs(residual)
        weights = np.minimum(1., delta/np.maximum(mag, 1e-300))
        wr = np.sqrt(np.r_[weights, weights])
        updated = np.linalg.lstsq(xs*wr[:, None], y*wr, rcond=None)[0]
        change = np.linalg.norm(updated-beta)/max(1e-30, np.linalg.norm(beta))
        beta = updated
        if change < 1e-11:
            converged = True
            break
    assert converged, (multiplier, iteration, change)
    theta = beta/col
    residual = y_complex-x_complex@theta
    weights = np.minimum(1., delta/np.maximum(np.abs(residual), 1e-300))
    return theta, {"iterations": iteration, "delta_A": float(delta),
                   "weight_min": float(weights.min()),
                   "downweighted_groups": int(np.sum(weights < 1.-1e-12)),
                   "groups": int(len(weights)), "converged": True,
                   "mean_weight_by_harmonic": {str(int(h+1)): float(w.mean())
                                               for h, w in zip(hs, weights.reshape(-1, 4))}}


def main():
    records = lab52.records()
    old = json.loads((WF/"LAB53_WORKFLOW_B_GAMMA_M_20261106/results.json").read_text(encoding="utf-8"))
    all_h = np.arange(20)
    ls, _ = fit(records["H0"], all_h, float("inf"))
    old_ls = np.r_[old["fits"]["joint_unconstrained"]["capacitance_coefficients_pF"],
                   old["fits"]["joint_unconstrained"]["gamma_m"]]
    assert np.max(np.abs(ls-old_ls)) < 1e-6
    cv = []
    for multiplier in MULTIPLIERS:
        fold_errors = []
        for validation in FOLDS:
            training = np.setdiff1d(all_h, validation)
            theta, _ = fit(records["H0"], training, multiplier)
            pred = lab53.predict(records["H0"], theta)[validation]
            obs = records["H0"]["obs"][validation]
            fold_errors.append(float(np.linalg.norm(pred-obs)/np.linalg.norm(obs)))
        cv.append({"multiplier": multiplier if np.isfinite(multiplier) else "inf",
                   "fold_relative_error_pct": [100*x for x in fold_errors],
                   "mean_squared_relative_error": float(np.mean(np.square(fold_errors)))})
    minimum = min(row["mean_squared_relative_error"] for row in cv)
    best = next(row for row in reversed(cv) if row["mean_squared_relative_error"] <= minimum+1e-10)
    selected = float(best["multiplier"])
    huber, diag = fit(records["H0"], all_h, selected)
    scores = {}
    for case in ("H0", "H2", "H3"):
        rec = records[case]
        sl = slice(0, 20) if case == "H0" else slice(10, 20)
        scores[case] = {name: lab53.score_band(rec["obs"], lab53.predict(rec, theta), sl)
                        for name, theta in (("LAB53_joint_LS", ls), ("LAB55_Huber", huber))}
        assert abs(scores[case]["LAB53_joint_LS"]["four_terminal"]["relative_error_pct"]-
                   old["scores"][case]["joint_unconstrained"]["four_terminal"]["relative_error_pct"]) < 1e-8
    out = {"experiment": "LAB55", "loss": "sum of isotropic complex-group Huber residual losses",
           "protocol": "H0 h1-20 four-block CV; H2/H3 h11-20 frozen; same LAB53 data and 5ns BE",
           "limitations": "Nominal magnetic and ground responses still derived from the 56-turn teacher; no independent calibration or physical measurements.",
           "input_sha256": {name: rec["sha256"] for name, rec in records.items()},
           "cv": cv, "selected_multiplier": best["multiplier"],
           "selected_cv_relative_error_pct": float(100*np.sqrt(best["mean_squared_relative_error"])),
           "baseline_reproduction_max_abs": float(np.max(np.abs(ls-old_ls))),
           "fits": {name: {"capacitance_coefficients_pF": theta[:6].tolist(), "gamma_m": float(theta[6]),
                            "energy_eigenvalues_pF": np.linalg.eigvalsh(lab53.matrix(theta[:6])).tolist()}
                    for name, theta in (("LAB53_joint_LS", ls), ("LAB55_Huber", huber))},
           "huber_diagnostics": diag, "scores": scores}
    (HERE/"results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_multiplier": best["multiplier"],
                      "cv_error_pct": out["selected_cv_relative_error_pct"],
                      "huber_diagnostics": diag,
                      "four_terminal_error_pct": {case: {name: result["four_terminal"]["relative_error_pct"]
                                                      for name, result in models.items()}
                                                   for case, models in scores.items()},
                      "energy_eigenvalues_pF": out["fits"]["LAB55_Huber"]["energy_eigenvalues_pF"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
