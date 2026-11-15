"""LAB56: isolate robust residual loss from Huber's frequency reweighting.

Read-only dependencies: LAB53--LAB55. Writes only to this LAB56 directory.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent


def import_lab(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab53 = import_lab("lab53_run", WF/"LAB53_WORKFLOW_B_GAMMA_M_20261106/run.py")
lab54 = import_lab("lab54_run", WF/"LAB54_WORKFLOW_B_WEAK_DIRECTION_REG_20261106/run.py")
lab55 = import_lab("lab55_run", WF/"LAB55_WORKFLOW_B_HUBER_FIT_20261106/run.py")
lab52 = lab53.lab52

ALL_H = np.arange(20)
FOLDS = [np.arange(i, i+5) for i in (0, 5, 10, 15)]
K_GRID = [0.1, 0.2, 0.3, 0.5, 0.75, 1., 2., 4., 8., float("inf")]
BANDS = {"h1_10": slice(0, 10), "h11_20": slice(10, 20), "h1_20": slice(0, 20)}
CHANNELS = ["four_terminal", "primary_CM", "secondary_CM", "primary_DM", "secondary_DM"]


def complex_system(rec, hs):
    x = np.concatenate([rec["design"][hs], rec["mag"][hs, :, None]], axis=2).reshape(-1, 7)
    y = (rec["obs"][hs]-rec["mag"][hs]-rec["ground"][hs]).ravel()
    return x, y


def weighted_ls(xc, yc, weights):
    """Exact seven-coordinate WLS; each complex residual has one scalar weight."""
    x = np.r_[xc.real, xc.imag]
    y = np.r_[yc.real, yc.imag]
    wr = np.sqrt(np.r_[weights, weights])
    xw, yw = x*wr[:, None], y*wr
    col = np.linalg.norm(xw, axis=0)
    assert np.all(col > 0)
    return np.linalg.lstsq(xw/col, yw, rcond=None)[0]/col


def fit_ls(rec, hs):
    xc, yc = complex_system(rec, hs)
    return weighted_ls(xc, yc, np.ones(len(yc)))


def huber_weights(residual, delta):
    return np.minimum(1., delta/np.maximum(np.abs(residual), 1e-300))


def fit_huber(rec, hs, k):
    xc, yc = complex_system(rec, hs)
    ls = weighted_ls(xc, yc, np.ones(len(yc)))
    if np.isinf(k):
        return ls, np.ones(len(yc)), {"iterations": 0, "delta_A": None, "converged": True}
    delta = float(k*np.median(np.abs(yc-xc@ls)))
    assert delta > 0
    theta = ls
    for iteration in range(1, 1501):
        weights = huber_weights(yc-xc@theta, delta)
        updated = weighted_ls(xc, yc, weights)
        change = np.linalg.norm(xc@(updated-theta))/max(np.linalg.norm(yc), 1e-30)
        theta = updated
        if change < 1e-11:
            break
    else:
        raise RuntimeError(f"Huber IRLS did not converge for k={k}")
    weights = huber_weights(yc-xc@theta, delta)
    return theta, weights, {"iterations": iteration, "delta_A": delta,
                            "converged": True, "downweighted_groups": int(np.sum(weights < 1-1e-12)),
                            "weight_min": float(weights.min())}


def fit_fwls(rec, hs, huber_group_weights):
    """Four terminal groups share each harmonic's Huber-derived mean weight."""
    xc, yc = complex_system(rec, hs)
    mean_by_h = huber_group_weights.reshape(len(hs), 4).mean(axis=1)
    return weighted_ls(xc, yc, np.repeat(mean_by_h, 4)), mean_by_h


def weighted_psd_ls(rec, hs, weights):
    """Minimize weighted quadratic over the PSD 3x3 energy matrix and free gamma."""
    x = lab53.design_real(rec["design"][hs])
    b = lab53.vector(rec["mag"][hs])
    y = lab53.vector(rec["obs"][hs]-rec["mag"][hs]-rec["ground"][hs])
    wr = np.sqrt(np.r_[weights, weights])
    x, b, y = x*wr[:, None], b*wr, y*wr
    a = x*lab53.FROB_TO_Z
    q = b/np.linalg.norm(b)
    ap, yp = a-np.outer(q, q@a), y-q*(q@y)
    u0 = np.linalg.lstsq(ap, yp, rcond=None)[0]
    active = bool(np.linalg.eigvalsh(lab53.frob_to_matrix(u0))[0] < -1e-10)
    if not active:
        u, iterations = u0, 0
    else:
        gram, rhs = ap.T@ap, ap.T@yp
        lip = float(np.linalg.eigvalsh(gram)[-1])
        u = lab53.project_psd(u0)
        v, t = u.copy(), 1.
        objective = lambda w: float(0.5*w@gram@w-rhs@w)
        old_obj = objective(u)
        for iterations in range(1, 100001):
            candidate = lab53.project_psd(v-(gram@v-rhs)/lip)
            obj = objective(candidate)
            if obj > old_obj+1e-14:
                v, t = u.copy(), 1.
                candidate = lab53.project_psd(v-(gram@v-rhs)/lip)
                obj = objective(candidate)
            tnew = (1+np.sqrt(1+4*t*t))/2
            v = candidate+((t-1)/tnew)*(candidate-u)
            u, t, old_obj = candidate, tnew, obj
            if iterations % 100 == 0:
                mapping = lip*np.linalg.norm(u-lab53.project_psd(u-(gram@u-rhs)/lip))
                if mapping/max(np.linalg.norm(rhs), 1e-30) < 1e-9:
                    break
        else:
            raise RuntimeError("Weighted PSD quadratic failed to converge")
    z = u*lab53.FROB_TO_Z
    gamma = float(b@(y-x@z)/(b@b))
    return np.r_[z, gamma], active, iterations


def fit_huber_psd(rec, hs, k, huber_fit=None):
    if huber_fit is None:
        huber_fit = fit_huber(rec, hs, k)
    theta, _, huber_diag = huber_fit
    # A feasible global unconstrained optimum is already the constrained optimum.
    if np.linalg.eigvalsh(lab53.matrix(theta[:6]))[0] >= -1e-10:
        return theta.copy(), {"psd_active": False, "iterations": 0,
                              "equals_unconstrained_huber": True}
    xc, yc = complex_system(rec, hs)
    delta = huber_diag["delta_A"]
    theta, _, _ = weighted_psd_ls(rec, hs, np.ones(len(yc)))
    active_count = 0
    for iteration in range(1, 1501):
        weights = huber_weights(yc-xc@theta, delta)
        updated, active, _ = weighted_psd_ls(rec, hs, weights)
        active_count += int(active)
        change = np.linalg.norm(xc@(updated-theta))/max(np.linalg.norm(yc), 1e-30)
        theta = updated
        if change < 1e-10:
            break
    else:
        raise RuntimeError("Huber-PSD did not converge")
    assert np.linalg.eigvalsh(lab53.matrix(theta[:6]))[0] > -1e-7
    return theta, {"psd_active": True, "iterations": iteration,
                   "weighted_psd_active_iterations": active_count,
                   "equals_unconstrained_huber": False}


def score_cv(rec, fitter):
    folds = []
    for valid in FOLDS:
        train = np.setdiff1d(ALL_H, valid)
        theta = fitter(train)
        pred = lab53.predict(rec, theta)[valid]
        obs = rec["obs"][valid]
        folds.append(float(np.linalg.norm(pred-obs)/np.linalg.norm(obs)))
    return {"fold_relative_error_pct": [100*x for x in folds],
            "root_mean_square_relative_error_pct": float(100*np.sqrt(np.mean(np.square(folds))))}


def fit_models(rec, k):
    ls = fit_ls(rec, ALL_H)
    regularized, reg_diag = lab54.fit(rec, ALL_H, 1e-4)
    huber = fit_huber(rec, ALL_H, k)
    fwls, frequency_weights = fit_fwls(rec, ALL_H, huber[1])
    huber_psd, psd_diag = fit_huber_psd(rec, ALL_H, k, huber)
    return {"LS": ls, "REG_PSD": regularized, "Huber": huber[0],
            "FWLS": fwls, "Huber_PSD": huber_psd}, {
                "REG_PSD": reg_diag, "Huber": huber[2], "Huber_PSD": psd_diag,
                "huber_group_weights": huber[1].reshape(20, 4).tolist(),
                "frequency_weights": frequency_weights.tolist()}


def all_scores(records, models):
    return {case: {band: {name: lab53.score_band(rec["obs"], lab53.predict(rec, theta), sl)
                                for name, theta in models.items()}
                         for band, sl in BANDS.items()}
            for case, rec in records.items()}


def per_harmonic_rows(records, models):
    rows, summary = [], []
    for case, rec in records.items():
        obs = rec["obs"]
        threshold = 0.01*np.max(np.abs(obs), axis=0)
        for name, theta in models.items():
            pred = lab53.predict(rec, theta)
            for h in range(20):
                o, p = obs[h], pred[h]
                summary.append({"case": case, "model": name, "harmonic": h+1,
                                "frequency_MHz": (h+1)/10,
                                "reference_norm_mA": float(1e3*np.linalg.norm(o)),
                                "complex_error_norm_mA": float(1e3*np.linalg.norm(p-o)),
                                "complex_relative_error_pct": float(100*np.linalg.norm(p-o)/np.linalg.norm(o)) if np.linalg.norm(o)>0 else None})
                for terminal in range(4):
                    phase = float(np.degrees(np.angle(p[terminal]/o[terminal]))) if abs(o[terminal]) >= threshold[terminal] and abs(o[terminal])>0 else None
                    rows.append({"case": case, "model": name, "harmonic": h+1,
                                 "frequency_MHz": (h+1)/10, "terminal": ["P+", "P-", "S+", "S-"][terminal],
                                 "observed_real_mA": float(1e3*o[terminal].real),
                                 "observed_imag_mA": float(1e3*o[terminal].imag),
                                 "predicted_real_mA": float(1e3*p[terminal].real),
                                 "predicted_imag_mA": float(1e3*p[terminal].imag),
                                 "observed_amplitude_mA": float(1e3*abs(o[terminal])),
                                 "predicted_amplitude_mA": float(1e3*abs(p[terminal])),
                                 "amplitude_error_mA": float(1e3*(abs(p[terminal])-abs(o[terminal]))),
                                 "complex_abs_error_mA": float(1e3*abs(p[terminal]-o[terminal])),
                                 "complex_relative_error_pct": float(100*abs(p[terminal]-o[terminal])/abs(o[terminal])) if abs(o[terminal])>0 else None,
                                 "phase_error_deg": phase,
                                 "phase_reference_below_1pct_max": phase is None})
    return rows, summary


def write_csv(name, rows):
    with (HERE/name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def perturb_records(original, scenario, seed=None, sign=None, noise_complex_rms=None,
                    anomaly_magnitude=None):
    records = {case: dict(rec) for case, rec in original.items()}
    if scenario == "current_noise":
        rng = np.random.default_rng(seed)
        rec = records["H0"]
        noise = noise_complex_rms/np.sqrt(2)*(rng.normal(size=rec["obs"].shape)+1j*rng.normal(size=rec["obs"].shape))
        rec["obs"] = rec["obs"]+noise
    elif scenario == "isolated_anomalies":
        rng = np.random.default_rng(seed)
        rec = records["H0"]
        obs = rec["obs"].copy().ravel()
        positions = rng.choice(len(obs), 3, replace=False)
        obs[positions] += anomaly_magnitude*np.exp(1j*rng.uniform(-np.pi, np.pi, size=3))
        rec["obs"] = obs.reshape(20, 4)
    elif scenario == "frequency_background":
        factor = 1+sign*0.005*(np.arange(1, 21)-10.5)/9.5
        for rec in records.values():
            rec["mag"] = rec["mag"]*factor[:, None]
    else:
        raise ValueError(scenario)
    return records


def stress_test(original, clean_models, k):
    signal_rms = float(np.sqrt(np.mean(np.abs(original["H0"]["obs"])**2)))
    ls_residual = original["H0"]["obs"]-lab53.predict(original["H0"], clean_models["LS"])
    anomaly_magnitude = float(10*np.median(np.abs(ls_residual)))
    rows = []
    runs = [("current_noise", seed, None) for seed in range(20)]
    runs += [("isolated_anomalies", seed, None) for seed in range(20)]
    runs += [("frequency_background", None, sign) for sign in (-1, 1)]
    for scenario, seed, sign in runs:
        records = perturb_records(original, scenario, seed, sign, .01*signal_rms, anomaly_magnitude)
        rec = records["H0"]
        ls = fit_ls(rec, ALL_H)
        huber_fit = fit_huber(rec, ALL_H, k)
        huber, weights, _ = huber_fit
        fwls, _ = fit_fwls(rec, ALL_H, weights)
        huber_psd, _ = fit_huber_psd(rec, ALL_H, k, huber_fit)
        for name, theta in (("LS", ls), ("Huber", huber), ("FWLS", fwls), ("Huber_PSD", huber_psd)):
            drift = theta[:6]-clean_models[name][:6]
            row = {"scenario": scenario, "seed": seed, "sign": sign, "method": name,
                   "capacitance_vector_drift_pct": float(100*np.linalg.norm(drift)/np.linalg.norm(clean_models[name][:6])),
                   "gamma_absolute_drift": float(abs(theta[6]-clean_models[name][6])),
                   "minimum_energy_eigenvalue_pF": float(np.linalg.eigvalsh(lab53.matrix(theta[:6]))[0])}
            for case in ("H2", "H3"):
                score = lab53.score_band(records[case]["obs"], lab53.predict(records[case], theta), BANDS["h11_20"])
                row[f"{case}_four_terminal_error_pct"] = score["four_terminal"]["relative_error_pct"]
                row[f"{case}_primary_CM_error_pct"] = score["primary_CM"]["relative_error_pct"]
                row[f"{case}_secondary_CM_error_pct"] = score["secondary_CM"]["relative_error_pct"]
            rows.append(row)
    return rows, {"current_noise_complex_rms_A": .01*signal_rms,
                  "isolated_anomaly_magnitude_A": anomaly_magnitude,
                  "replicates_per_random_scenario": 20,
                  "frequency_background_signs": [-1, 1]}


def main():
    records = lab52.records()
    h0 = records["H0"]
    search = []
    for k in K_GRID:
        result = score_cv(h0, lambda train, k=k: fit_huber(h0, train, k)[0])
        search.append({"k": k if np.isfinite(k) else "inf", **result})
    best_error = min(row["root_mean_square_relative_error_pct"] for row in search)
    selected = next(row for row in reversed(search) if row["root_mean_square_relative_error_pct"] <= best_error+1e-8)
    k = float(selected["k"])

    models, diagnostics = fit_models(h0, k)
    cv = {
        "LS": score_cv(h0, lambda train: fit_ls(h0, train)),
        "REG_PSD": score_cv(h0, lambda train: lab54.fit(h0, train, 1e-4)[0]),
        "Huber": selected,
        "FWLS": score_cv(h0, lambda train: fit_fwls(h0, train, fit_huber(h0, train, k)[1])[0]),
        "Huber_PSD": score_cv(h0, lambda train: fit_huber_psd(h0, train, k)[0]),
    }
    old53 = json.loads((WF/"LAB53_WORKFLOW_B_GAMMA_M_20261106/results.json").read_text(encoding="utf-8"))
    old54 = json.loads((WF/"LAB54_WORKFLOW_B_WEAK_DIRECTION_REG_20261106/results.json").read_text(encoding="utf-8"))
    old55 = json.loads((WF/"LAB55_WORKFLOW_B_HUBER_FIT_20261106/results.json").read_text(encoding="utf-8"))
    expected_ls = np.r_[old53["fits"]["joint_unconstrained"]["capacitance_coefficients_pF"], old53["fits"]["joint_unconstrained"]["gamma_m"]]
    expected_reg = np.r_[old54["parameters"]["LAB54_selected_reg_PSD"]["capacitance_coefficients_pF"], old54["parameters"]["LAB54_selected_reg_PSD"]["gamma_m"]]
    assert np.max(np.abs(models["LS"]-expected_ls)) < 1e-6
    assert np.max(np.abs(models["REG_PSD"]-expected_reg)) < 1e-6
    assert abs(cv["LS"]["root_mean_square_relative_error_pct"]-2.088635302272297) < 1e-5
    old55_theta = np.r_[old55["fits"]["LAB55_Huber"]["capacitance_coefficients_pF"], old55["fits"]["LAB55_Huber"]["gamma_m"]]
    parity_55 = float(np.max(np.abs(fit_huber(h0, ALL_H, .5)[0]-old55_theta)))
    assert parity_55 < 1e-5, parity_55
    scores = all_scores(records, models)
    harmonic_rows, harmonic_summary = per_harmonic_rows(records, models)
    amplitude_phase = {}
    for case in records:
        amplitude_phase[case] = {}
        for band, sl in BANDS.items():
            amplitude_phase[case][band] = {}
            for name in models:
                selected_rows = [row for row in harmonic_rows if row["case"] == case and row["model"] == name
                                 and sl.start < row["harmonic"] <= sl.stop]
                phases = [abs(row["phase_error_deg"]) for row in selected_rows if row["phase_error_deg"] is not None]
                amplitude_phase[case][band][name] = {
                    "median_abs_amplitude_error_mA": float(np.median([abs(row["amplitude_error_mA"]) for row in selected_rows])),
                    "median_abs_phase_error_deg": float(np.median(phases)) if phases else None,
                    "phase_valid_count": len(phases), "phase_excluded_low_reference_count": len(selected_rows)-len(phases)}
    stress_rows, stress_setup = stress_test(records, models, k)
    stress_summary = {}
    for scenario in ("current_noise", "isolated_anomalies", "frequency_background"):
        stress_summary[scenario] = {}
        for name in ("LS", "Huber", "FWLS", "Huber_PSD"):
            selected_rows = [row for row in stress_rows if row["scenario"] == scenario and row["method"] == name]
            drift = np.array([row["capacitance_vector_drift_pct"] for row in selected_rows])
            stress_summary[scenario][name] = {
                "n": len(selected_rows), "median_capacitance_vector_drift_pct": float(np.median(drift)),
                "drift_q25_q75_pct": np.percentile(drift, [25, 75]).tolist(),
                "maximum_capacitance_vector_drift_pct": float(np.max(drift)),
                "negative_energy_count": int(sum(row["minimum_energy_eigenvalue_pF"] < -1e-7 for row in selected_rows)),
                "median_gamma_absolute_drift": float(np.median([row["gamma_absolute_drift"] for row in selected_rows])),
                "median_H2_four_terminal_error_pct": float(np.median([row["H2_four_terminal_error_pct"] for row in selected_rows])),
                "median_H3_four_terminal_error_pct": float(np.median([row["H3_four_terminal_error_pct"] for row in selected_rows]))}

    def timed(name):
        if name == "LS": return fit_ls(h0, ALL_H)
        if name == "REG_PSD": return lab54.fit(h0, ALL_H, 1e-4)[0]
        if name == "Huber": return fit_huber(h0, ALL_H, k)[0]
        if name == "FWLS":
            _, w, _ = fit_huber(h0, ALL_H, k)
            return fit_fwls(h0, ALL_H, w)[0]
        return fit_huber_psd(h0, ALL_H, k)[0]

    timing = {}
    for name in models:
        duration = []
        for _ in range(20):
            start = perf_counter()
            timed(name)
            duration.append(1000*(perf_counter()-start))
        timing[name] = {"median_ms": float(np.median(duration)), "min_ms": float(np.min(duration)),
                        "max_ms": float(np.max(duration)), "repeats": len(duration),
                        "excludes_data_loading": True}

    result = {"protocol": "LAB56, saved H0/H2/H3 only; H0 CV; H2/H3 frozen; five model comparison",
              "input_sha256": {case: rec["sha256"] for case, rec in records.items()},
              "method_name_note": "REG_PSD is LAB54 weak-direction regularized PSD LS, not WLS; FWLS is the explicit frequency WLS.",
              "k_search": search, "selected_k": selected["k"], "cv": cv,
              "parameters": {name: {"capacitance_coefficients_pF": theta[:6].tolist(), "gamma_m": float(theta[6]),
                                    "energy_eigenvalues_pF": np.linalg.eigvalsh(lab53.matrix(theta[:6])).tolist()}
                             for name, theta in models.items()},
              "diagnostics": diagnostics, "scores": scores, "amplitude_phase_summary": amplitude_phase,
              "timing": timing,
              "stress_setup": stress_setup, "stress_summary": stress_summary, "stress_rows": stress_rows,
              "parity": {"LAB53_LS_max_abs": float(np.max(np.abs(models["LS"]-expected_ls))),
                         "LAB54_REG_PSD_max_abs": float(np.max(np.abs(models["REG_PSD"]-expected_reg))),
                         "LAB55_Huber_k0.5_max_abs": parity_55},
              "phase_omission_count": int(sum(row["phase_reference_below_1pct_max"] for row in harmonic_rows))}
    (HERE/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv("per_terminal_harmonic.csv", harmonic_rows)
    write_csv("per_harmonic.csv", harmonic_summary)
    write_csv("stress_runs.csv", stress_rows)
    print(json.dumps({"selected_k": selected["k"], "huber_psd": diagnostics["Huber_PSD"],
                      "frequency_weights": diagnostics["frequency_weights"],
                      "scores_h11_20_four_pct": {case: {name: scores[case]["h11_20"][name]["four_terminal"]["relative_error_pct"] for name in models}
                                                 for case in ("H2", "H3")},
                      "stress_rows": len(stress_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
