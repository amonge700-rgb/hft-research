"""One magnetic-scale nuisance in the archived four-terminal CM/DM fit.

Only H0/H2/H3 saved data are read. LAB52 supplies the unchanged 5 ns BE
magnetic, projected-ground, and six-capacitance design calculations.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
spec = importlib.util.spec_from_file_location("lab52_run", WF / "LAB52_BACKGROUND_SENSITIVITY_20261105/run.py")
assert spec and spec.loader
lab52 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab52)
lab51 = lab52.lab51
SQRT2 = np.sqrt(2.)
FROB_TO_Z = np.array([1., 1., 1., 1/SQRT2, 1/SQRT2, 1/SQRT2])


def vector(a):
    return np.r_[a.real.ravel(), a.imag.ravel()]


def design_real(a):
    return np.r_[a.real.reshape(-1, a.shape[-1]), a.imag.reshape(-1, a.shape[-1])]


def matrix(z):
    return np.array([[z[0], z[3], z[4]],
                     [z[3], z[1], z[5]],
                     [z[4], z[5], z[2]]])


def frob_to_matrix(u):
    return matrix(u * FROB_TO_Z)


def matrix_to_frob(m):
    return np.array([m[0, 0], m[1, 1], m[2, 2],
                     SQRT2*m[0, 1], SQRT2*m[0, 2], SQRT2*m[1, 2]])


def project_psd(u):
    eig, q = np.linalg.eigh(frob_to_matrix(u))
    return matrix_to_frob((q * np.maximum(eig, 0.)) @ q.T)


def system(data, magnetic_scale=1.):
    r = data["H0"]
    x = design_real(r["design"])
    b = vector(magnetic_scale * r["mag"])
    y = vector(r["obs"] - magnetic_scale*r["mag"] - r["ground"])
    return x, b, y


def unconstrained(data, magnetic_scale=1.):
    x, b, y = system(data, magnetic_scale)
    col = np.linalg.norm(np.column_stack([x, b]), axis=0)
    xs = np.column_stack([x, b]) / col
    theta = np.linalg.lstsq(xs, y, rcond=None)[0] / col
    return theta


def constrained_psd(data, magnetic_scale=1., max_iter=100000):
    x, b, y = system(data, magnetic_scale)
    a = x * FROB_TO_Z
    q = b / np.linalg.norm(b)
    ap = a - np.outer(q, q @ a)
    yp = y - q * (q @ y)
    lip = np.linalg.svd(ap, compute_uv=False)[0]**2
    u = project_psd(np.linalg.lstsq(ap, yp, rcond=None)[0])
    v, t = u.copy(), 1.
    objective = lambda w: float(np.linalg.norm(ap@w-yp)**2 / 2)
    old_obj = objective(u)
    for k in range(1, max_iter+1):
        grad = ap.T @ (ap @ v - yp)
        candidate = project_psd(v - grad/lip)
        new_obj = objective(candidate)
        if new_obj > old_obj + 1e-14:
            v, t = u.copy(), 1.
            candidate = project_psd(v - (ap.T @ (ap @ v - yp))/lip)
            new_obj = objective(candidate)
        tnew = (1 + np.sqrt(1 + 4*t*t))/2
        v = candidate + ((t-1)/tnew)*(candidate-u)
        u, t, old_obj = candidate, tnew, new_obj
        if k % 100 == 0 or k == max_iter:
            g = ap.T @ (ap@u-yp)
            mapping = lip * np.linalg.norm(u-project_psd(u-g/lip))
            normalized_kkt = mapping / max(1e-30, np.linalg.norm(ap.T@yp))
            if normalized_kkt < 1e-9:
                break
    z = u * FROB_TO_Z
    gamma = float(np.dot(b, y-x@z) / np.dot(b, b))
    assert np.linalg.eigvalsh(matrix(z))[0] > -1e-7
    assert normalized_kkt < 1e-7, (k, normalized_kkt)
    return np.r_[z, gamma], {"iterations": k, "normalized_projected_gradient": float(normalized_kkt),
                              "objective_A2_half": old_obj}


def diagnostics(data):
    x, b, _ = system(data)
    full = np.column_stack([x, b])
    scales = np.linalg.norm(full, axis=0)
    normalized = full / scales
    sv = np.linalg.svd(normalized, compute_uv=False)
    q = normalized[:, -1]
    x6 = normalized[:, :6]
    projected = x6 - np.outer(q, q@x6)
    sv0 = np.linalg.svd(x6, compute_uv=False)
    svp = np.linalg.svd(projected, compute_uv=False)
    fim = normalized.T@normalized
    covariance_shape = np.linalg.inv(fim)
    std = np.sqrt(np.diag(covariance_shape))
    corr = covariance_shape / np.outer(std, std)
    f0, feff = x6.T@x6, projected.T@projected
    return {
        "column_order": ["Mpp", "Mss", "Mcc", "Mps", "Mpc", "Msc", "gamma_m"],
        "coefficient_units": ["pF"]*6+["dimensionless"],
        "real_observations": int(full.shape[0]),
        "column_norms_native_units_A": scales.tolist(),
        "rank_full_scaled": int(np.linalg.matrix_rank(normalized)),
        "singular_values_full_scaled": sv.tolist(),
        "condition_full_scaled": float(sv[0]/sv[-1]),
        "rank_capacitance_only_scaled": int(np.linalg.matrix_rank(x6)),
        "singular_values_capacitance_only_scaled": sv0.tolist(),
        "rank_capacitance_after_gamma_projection": int(np.linalg.matrix_rank(projected)),
        "singular_values_capacitance_after_gamma_projection": svp.tolist(),
        "minimum_singular_retained_fraction": float(svp[-1]/sv0[-1]),
        "schur_eigenvalues_scaled": np.linalg.eigvalsh(feff).tolist(),
        "capacitance_eigenvalues_scaled": np.linalg.eigvalsh(f0).tolist(),
        "conditional_information_diagonal_fraction": (np.diag(feff)/np.diag(f0)).tolist(),
        "capacitance_column_cosine_with_gamma": (x6.T@q).tolist(),
        "ls_parameter_correlation": corr.tolist(),
        "note": "Unit-column Gram information, not a noise-calibrated Fisher matrix or real confidence interval."}


def predict(rec, theta):
    return ((1+theta[6])*rec["mag"] + rec["ground"]
            + np.einsum("hij,j->hi", rec["design"], theta[:6]))


def score_band(obs, pred, sl):
    return {name: lab51.score(obs[sl]@transform.T, pred[sl]@transform.T)
            for name, transform in lab51.CHANNELS.items()}


def main():
    data = lab52.records()
    baseline = np.r_[lab52.solve(data, 0, 0, 6)[0], 0.]
    joint = unconstrained(data)
    psd, opt = constrained_psd(data)
    # A common magnetic scaling is an exact reparameterization, not robustness
    # against frequency-dependent or topology-dependent magnetic errors.
    invariance = {}
    for alpha in (-0.005, 0.005):
        altered = unconstrained(data, 1+alpha)
        altered_psd, _ = constrained_psd(data, 1+alpha)
        invariance[str(alpha)] = {"max_capacitance_shift_pF": float(np.max(np.abs(altered[:6]-joint[:6]))),
                                  "fitted_gamma": float(altered[6]),
                                  "effective_magnetic_scale": float((1+alpha)*(1+altered[6])),
                                  "psd_max_capacitance_shift_pF": float(np.max(np.abs(altered_psd[:6]-psd[:6]))),
                                  "psd_effective_magnetic_scale": float((1+alpha)*(1+altered_psd[6]))}
        assert np.max(np.abs(altered[:6]-joint[:6])) < 1e-6
        assert np.max(np.abs(altered_psd[:6]-psd[:6])) < 1e-6
        for name in ("H2", "H3"):
            rec = data[name]
            p_alt = ((1+alpha)*(1+altered[6])*rec["mag"] + rec["ground"]
                     + np.einsum("hij,j->hi", rec["design"], altered[:6]))
            assert np.max(np.abs(p_alt-predict(rec, joint))) < 1e-12
    models = {"LAB51_fixed_six": baseline, "joint_unconstrained": joint, "joint_psd": psd}
    result = {"protocol": "Saved H0 h1-20 fit, H2/H3 h11-20 frozen; 5 ns BE; no new simulation.",
              "warning": "Magnetic and ground nominal backgrounds still originate from the 56-turn teacher; mathematical feasibility only.",
              "input_sha256": {name: rec["sha256"] for name, rec in data.items()},
              "teacher_matrix_sha256": {
                  name: hashlib.sha256((WF/"LAB33_CLOSEDLOOP_4T_20261020"/name).read_bytes()).hexdigest()
                  for name in ("LAB30_L56_100KHZ_20261020.csv", "LAB30_R56_100KHZ_20261020.csv",
                               "LAB29_CNODE_IW56_20261020.csv")},
              "design": diagnostics(data),
              "fits": {name: {"capacitance_coefficients_pF": theta[:6].tolist(),
                              "gamma_m": float(theta[6]),
                              "minimum_energy_eigenvalue_pF": float(np.linalg.eigvalsh(matrix(theta[:6]))[0]),
                              "energy_eigenvalues_pF": np.linalg.eigvalsh(matrix(theta[:6])).tolist()}
                       for name, theta in models.items()},
              "psd_solver": opt, "magnetic_scale_reparameterization": invariance,
              "scores": {}}
    rows = []
    for name in ("H0", "H2", "H3"):
        rec = data[name]
        sl = slice(0, 20) if name == "H0" else slice(10, 20)
        result["scores"][name] = {}
        for model_name, theta in models.items():
            p = predict(rec, theta)
            result["scores"][name][model_name] = score_band(rec["obs"], p, sl)
            for h in range(1, 21):
                d = {"case": name, "model": model_name, "harmonic": h,
                     "frequency_MHz": h/10, "scoring_band": name != "H0" and h >= 11}
                for channel, transform in lab51.CHANNELS.items():
                    obs_h = rec["obs"][h-1] @ transform.T
                    pred_h = p[h-1] @ transform.T
                    d[f"{channel}_obs_mA"] = float(1e3*np.linalg.norm(obs_h))
                    d[f"{channel}_pred_mA"] = float(1e3*np.linalg.norm(pred_h))
                    d[f"{channel}_abs_error_mA"] = float(1e3*np.linalg.norm(obs_h-pred_h))
                    d[f"{channel}_relative_error_pct"] = float(100*np.linalg.norm(obs_h-pred_h)/np.linalg.norm(obs_h)) if np.linalg.norm(obs_h) else None
                rows.append(d)
    previous = json.loads((WF/"LAB51_TOTAL_PORT_CURRENT_20261105/results.json").read_text(encoding="utf-8"))
    for name in ("H2", "H3"):
        for channel in lab51.CHANNELS:
            actual = result["scores"][name]["LAB51_fixed_six"][channel]["relative_error_pct"]
            expected = previous["scores"][name]["h11_20"]["M2_six6"][channel]["relative_error_pct"]
            assert abs(actual-expected) < 1e-8, (name, channel, actual, expected)
    (HERE/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE/"per_harmonic.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"gamma_m": float(joint[6]), "fit": result["fits"],
                      "psd_solver": opt,
                      "H2_four": {k: v["four_terminal"]["relative_error_pct"] for k,v in result["scores"]["H2"].items()},
                      "H3_four": {k: v["four_terminal"]["relative_error_pct"] for k,v in result["scores"]["H3"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
