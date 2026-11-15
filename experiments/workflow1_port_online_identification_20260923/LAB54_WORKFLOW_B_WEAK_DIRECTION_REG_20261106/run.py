"""LAB54: H0-only tuned, PSD-constrained weak-direction Tikhonov fit.

Read-only imports LAB53/LAB52 and archived H0/H2/H3. No simulation or teacher
capacitance truth is supplied to the estimator. All coefficients are in pF.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
spec = importlib.util.spec_from_file_location("lab53_run", WF / "LAB53_WORKFLOW_B_GAMMA_M_20261106/run.py")
assert spec and spec.loader
lab53 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab53)
lab52 = lab53.lab52
lab51 = lab53.lab51

LAMBDAS = [0., 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.]
FOLDS = [np.arange(i, i+5) for i in (0, 5, 10, 15)]


def xy(rec, harmonics):
    d = rec["design"][harmonics]
    x = lab53.design_real(d)
    b = lab53.vector(rec["mag"][harmonics])
    y = lab53.vector(rec["obs"][harmonics] - rec["mag"][harmonics] - rec["ground"][harmonics])
    return x, b, y


def fit(rec, harmonics, lam):
    x, b, y = xy(rec, harmonics)
    q = b / np.linalg.norm(b)
    xp = x - np.outer(q, q@x)
    yp = y - q*(q@y)
    col = np.linalg.norm(x, axis=0)
    assert np.all(col > 0)
    # Unit-column Schur/Fisher geometry; derive only from training harmonics.
    _, sv, vt = np.linalg.svd(xp/col, full_matrices=False)
    weak = vt[-1]
    a = xp*lab53.FROB_TO_Z
    r = (weak*col)*lab53.FROB_TO_Z
    gram = a.T@a + lam*np.outer(r, r)
    rhs = a.T@yp
    u0 = np.linalg.solve(gram, rhs)
    u = u0.copy()
    iterations = 0
    kkt = 0.
    if np.linalg.eigvalsh(lab53.frob_to_matrix(u0))[0] < -1e-10:
        lip = np.linalg.eigvalsh(gram)[-1]
        u = lab53.project_psd(u0)
        v, t = u.copy(), 1.
        objective = lambda w: float(0.5*w@gram@w - rhs@w)
        old_obj = objective(u)
        for iterations in range(1, 100001):
            cand = lab53.project_psd(v-(gram@v-rhs)/lip)
            obj = objective(cand)
            if obj > old_obj+1e-14:
                v, t = u.copy(), 1.
                cand = lab53.project_psd(v-(gram@v-rhs)/lip)
                obj = objective(cand)
            tnew = (1+np.sqrt(1+4*t*t))/2
            v = cand + ((t-1)/tnew)*(cand-u)
            u, t, old_obj = cand, tnew, obj
            if iterations % 100 == 0:
                kkt = lip*np.linalg.norm(u-lab53.project_psd(u-(gram@u-rhs)/lip))/max(1e-30, np.linalg.norm(rhs))
                if kkt < 1e-9:
                    break
        assert kkt < 1e-7, (iterations, kkt)
    z = u*lab53.FROB_TO_Z
    gamma = float(b@(y-x@z)/(b@b))
    return np.r_[z, gamma], {"weak_singular_value": float(sv[-1]),
                             "weak_vector": weak.tolist(),
                             "minimum_energy_eigenvalue_pF": float(np.linalg.eigvalsh(lab53.matrix(z))[0]),
                             "psd_active": bool(np.linalg.eigvalsh(lab53.frob_to_matrix(u0))[0] < -1e-10),
                             "iterations": iterations, "normalized_projected_gradient": kkt}


def main():
    data = lab52.records()
    previous = json.loads((WF/"LAB53_WORKFLOW_B_GAMMA_M_20261106/results.json").read_text(encoding="utf-8"))
    all_h = np.arange(20)
    zero, zero_diag = fit(data["H0"], all_h, 0.)
    prev_psd = np.r_[previous["fits"]["joint_psd"]["capacitance_coefficients_pF"],
                     previous["fits"]["joint_psd"]["gamma_m"]]
    assert np.max(np.abs(zero-prev_psd)) < 1e-5, (zero, prev_psd)

    cv_rows = []
    for lam in LAMBDAS:
        losses = []
        for fold_id, valid in enumerate(FOLDS, 1):
            train = np.setdiff1d(all_h, valid)
            theta, diag = fit(data["H0"], train, lam)
            rec = data["H0"]
            pred = lab53.predict(rec, theta)[valid]
            obs = rec["obs"][valid]
            rel = float(np.linalg.norm(pred-obs)/np.linalg.norm(obs))
            losses.append(rel**2)
            cv_rows.append({"lambda": lam, "fold": fold_id,
                            "heldout_harmonics": f"h{valid[0]+1}-h{valid[-1]+1}",
                            "relative_error_pct": 100*rel,
                            "squared_relative_error": rel**2,
                            "minimum_energy_eigenvalue_pF": diag["minimum_energy_eigenvalue_pF"],
                            "psd_active": diag["psd_active"]})
        assert len(losses) == 4
    cv_mean = {str(lam): float(np.mean([r["squared_relative_error"] for r in cv_rows if r["lambda"] == lam])) for lam in LAMBDAS}
    best_loss = min(cv_mean.values())
    selected = next(lam for lam in LAMBDAS if cv_mean[str(lam)] <= best_loss+1e-10)
    regularized, reg_diag = fit(data["H0"], all_h, selected)
    joint_ls = np.r_[previous["fits"]["joint_unconstrained"]["capacitance_coefficients_pF"],
                     previous["fits"]["joint_unconstrained"]["gamma_m"]]
    fixed = np.r_[previous["fits"]["LAB51_fixed_six"]["capacitance_coefficients_pF"], 0.]
    models = {"LAB51_fixed_six": fixed, "LAB53_joint_LS": joint_ls,
              "LAB53_joint_PSD": prev_psd, "LAB54_selected_reg_PSD": regularized}
    scores = {}
    for case in ("H0", "H2", "H3"):
        rec = data[case]
        sl = slice(0, 20) if case == "H0" else slice(10, 20)
        scores[case] = {name: lab53.score_band(rec["obs"], lab53.predict(rec, theta), sl)
                        for name, theta in models.items()}
        for name in ("LAB51_fixed_six", "LAB53_joint_LS", "LAB53_joint_PSD"):
            old_name = {"LAB51_fixed_six": "LAB51_fixed_six", "LAB53_joint_LS": "joint_unconstrained", "LAB53_joint_PSD": "joint_psd"}[name]
            assert abs(scores[case][name]["four_terminal"]["relative_error_pct"] -
                       previous["scores"][case][old_name]["four_terminal"]["relative_error_pct"]) < 1e-8
    out = {"experiment": "LAB54", "method": "H0-block-CV selected weak-direction Tikhonov plus PSD; gamma unpenalized",
           "limitations": "Nominal magnetic and ground backgrounds originate from the 56-turn teacher; no independent physical calibration.",
           "input_sha256": {name: rec["sha256"] for name, rec in data.items()},
           "lambda_grid": LAMBDAS, "cv_mean_squared_relative_error": cv_mean,
           "selected_lambda": selected, "selected_cv_error_pct": 100*np.sqrt(cv_mean[str(selected)]),
           "zero_matches_LAB53_max_abs": float(np.max(np.abs(zero-prev_psd))),
           "zero_diagnostics": zero_diag, "selected_diagnostics": reg_diag,
           "parameters": {name: {"capacitance_coefficients_pF": theta[:6].tolist(),
                                 "gamma_m": float(theta[6]),
                                 "energy_eigenvalues_pF": np.linalg.eigvalsh(lab53.matrix(theta[:6])).tolist()}
                          for name, theta in models.items()}, "scores": scores}
    (HERE/"results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE/"cv_folds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cv_rows[0]))
        writer.writeheader(); writer.writerows(cv_rows)
    print(json.dumps({"selected_lambda": selected, "cv_error_pct": out["selected_cv_error_pct"],
                      "coefficients_pF": regularized[:6].tolist(), "gamma_m": regularized[6],
                      "scores_four_pct": {case: {name: val["four_terminal"]["relative_error_pct"]
                                           for name, val in scores[case].items()} for case in scores}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
