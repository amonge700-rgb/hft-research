"""Frozen six-coordinate CM/DM contribution audit on archived H0-H3 spectra."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H0 = ROOT / "LAB38_FOUR_CURRENT_DAB_20261026"
H1 = ROOT / "LAB40_CROSS_OPERATING_DAB_20261026"
H2 = ROOT / "LAB42_CM_PAPER_PLAN_AUDIT_20261028"
H3 = ROOT / "LAB43_CM_POWER_CONDITION_20261028"
sys.path.insert(0, str(H3))
from score_power2 import forward, matrices, norm, spectrum  # noqa: E402
sys.path.insert(0, str(ROOT / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import T, basis, modal_h  # noqa: E402

FILES = {"H0": H0 / "closedloop_80us_5ns_four_current.csv",
         "H1": H1 / "closedloop_80us_5ns_four_current_bus90.csv",
         "H2": H2 / "closedloop_80us_5ns_four_current_bus110.csv",
         "H3": H3 / "closedloop_80us_5ns_four_current_power2.csv"}
MODES = {"primary_CM": [1, 1, 0, 0], "secondary_CM": [0, 0, 1, 1],
         "primary_DM": [.5, -.5, 0, 0], "secondary_DM": [0, 0, .5, -.5]}
TERMS = ["Mcc_cdot", "Mpc_dpdot", "Msc_dsdot"]


def projection_stats(terms, total):
    total_norm = norm(total)
    norms = [norm(terms[:, j]) for j in range(terms.shape[1])]
    return {"component_norm_A": dict(zip(TERMS, norms)),
            "sum_norm_A": total_norm,
            "component_norm_over_sum_norm": dict(zip(TERMS, [v / total_norm for v in norms])),
            "coherent_fraction": dict(zip(TERMS, [float(np.real(np.vdot(total, terms[:, j])) / total_norm**2)
                                                    for j in range(terms.shape[1])])),
            "cancellation_ratio": total_norm / sum(norms)}


def score(obs, mag, ground, design, z):
    cap_obs = obs - mag - ground
    cap_pred = np.einsum("hij,j->hi", design, z)
    total_pred = mag + ground + cap_pred
    out = {}
    for name, weights in MODES.items():
        w = np.asarray(weights)
        o_total, p_total = obs @ w, total_pred @ w
        o_cap, p_cap = cap_obs @ w, cap_pred @ w
        out[name] = {"total_observed_norm_A": norm(o_total),
                     "total_error_absolute_A": norm(o_total-p_total),
                     "total_error_relative": norm(o_total-p_total) / norm(o_total),
                     "cap_increment_observed_norm_A": norm(o_cap),
                     "cap_increment_error_absolute_A": norm(o_cap-p_cap),
                     "cap_increment_error_relative": norm(o_cap-p_cap) / norm(o_cap)}
    out["four_current"] = {"total_observed_norm_A": norm(obs),
                            "total_error_absolute_A": norm(obs-total_pred),
                            "total_error_relative": norm(obs-total_pred)/norm(obs),
                            "cap_increment_observed_norm_A": norm(cap_obs),
                            "cap_increment_error_absolute_A": norm(cap_obs-cap_pred),
                            "cap_increment_error_relative": norm(cap_obs-cap_pred)/norm(cap_obs)}
    return out


def complex_columns(prefix, x):
    return {prefix + "_real_A": float(x.real), prefix + "_imag_A": float(x.imag),
            prefix + "_mag_A": float(abs(x))}


def main():
    archive = json.loads((H3 / "results_power2.json").read_text(encoding="utf-8"))
    z = np.asarray(archive["frozen_z_pF"])
    z3 = np.asarray(archive["three_diagonal_z_pF"])
    assert z.shape == z3.shape == (6,) and np.all(z3[3:] == 0)
    zoff = z.copy()
    zoff[[4, 5]] = 0
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in FILES.items()}
    assert hashes["H0"] == archive["source_data_sha256"]
    assert hashes["H3"] == archive["new_data_sha256"]
    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14*np.eye(58)
    gnode = np.diag(c.sum(axis=1))
    hmap = modal_h(l, a)
    gport = hmap.T @ gnode @ hmap
    bases = basis()
    results, rows = {}, []
    for label, path in FILES.items():
        dt, f0, v, obs40 = spectrum(path)
        assert abs(f0 - 100000) < 1 and obs40.shape == (40, 4)
        mag40, _, ground40, design40 = forward(v, f0, dt, l, r, c, a, gport, bases)
        obs, mag, ground, design = [x[:20] for x in (obs40, mag40, ground40, design40)]
        cap = np.einsum("hij,j->hi", design, z)
        q = v[1:21] @ T.T
        h = np.arange(1, 21)
        sh = (1-np.exp(-2j*np.pi*h*f0*dt))/dt
        qdot = sh[:, None] * q * 1e-12
        terms = np.column_stack((z[2]*qdot[:, 2], z[4]*qdot[:, 0], z[5]*qdot[:, 1]))
        total_cm_cap = terms.sum(axis=1)
        wp = np.asarray(MODES["primary_CM"])
        ws = np.asarray(MODES["secondary_CM"])
        assert norm(total_cm_cap-cap @ wp) < 1e-12
        assert norm(total_cm_cap+cap @ ws) < 1e-12
        mps_p, mps_s = z[3]*qdot[:, 1], z[3]*qdot[:, 0]
        dp, ds = np.asarray(MODES["primary_DM"]), np.asarray(MODES["secondary_DM"])
        assert norm(cap @ dp-(z[0]*qdot[:, 0]+mps_p+z[4]*qdot[:, 2])) < 1e-12
        assert norm(cap @ ds-(mps_s+z[1]*qdot[:, 1]+z[5]*qdot[:, 2])) < 1e-12
        models = {"six_frozen": z, "Mpc_Msc_zero_frozen": zoff, "three_refit_H0": z3}
        scores = {name: score(obs, mag, ground, design, param) for name, param in models.items()}
        effects = {}
        for param_idx, name in ((3, "Mps"), (4, "Mpc"), (5, "Msc")):
            part = design[:, :, param_idx] * z[param_idx]
            effects[name] = {}
            for mode, weights in MODES.items():
                w = np.asarray(weights)
                numerator = norm(part @ w)
                denominator = norm(cap @ w)
                effects[name][mode] = {"norm_A": numerator,
                                       "norm_over_pred_cap_increment": numerator/denominator}
        results[label] = {"frequency_Hz": [float(x) for x in h*f0],
                          "cm_components": projection_stats(terms, total_cm_cap),
                          "Mps_primary_DM_norm_A": norm(mps_p),
                          "Mps_secondary_DM_norm_A": norm(mps_s),
                          "non_diagonal_mode_effects": effects,
                          "scores": scores}
        for k in range(20):
            row = {"condition": label, "harmonic": int(h[k]), "frequency_Hz": float(h[k]*f0),
                   "cancellation_ratio_at_harmonic": float(abs(total_cm_cap[k]) / sum(abs(terms[k])))}
            for term_name, value in zip(TERMS, terms[k]):
                row.update(complex_columns(term_name, value))
                row[term_name+"_phase_relative_to_sum_deg"] = float(np.angle(value/total_cm_cap[k], deg=True))
            row.update(complex_columns("primary_CM_cap_sum", total_cm_cap[k]))
            row.update(complex_columns("primary_CM_total_observed", obs[k] @ wp))
            row.update(complex_columns("primary_CM_total_six", (mag[k]+ground[k]+cap[k]) @ wp))
            row.update(complex_columns("primary_CM_total_off", (mag[k]+ground[k]+design[k] @ zoff) @ wp))
            row.update(complex_columns("primary_CM_total_three", (mag[k]+ground[k]+design[k] @ z3) @ wp))
            row.update(complex_columns("secondary_CM_total_observed", obs[k] @ ws))
            row.update(complex_columns("secondary_CM_total_six", (mag[k]+ground[k]+cap[k]) @ ws))
            row.update(complex_columns("secondary_CM_total_off", (mag[k]+ground[k]+design[k] @ zoff) @ ws))
            row.update(complex_columns("secondary_CM_total_three", (mag[k]+ground[k]+design[k] @ z3) @ ws))
            rows.append(row)
    assert len(rows) == 80
    with (HERE / "per_harmonic.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = {"input_sha256": hashes, "frequency_contract": "h1-h20 only, 100 kHz-2 MHz, last 10 us cycle",
              "frozen_M_order": ["Mpp", "Mss", "Mcc", "Mps", "Mpc", "Msc"],
              "frozen_M_pF": z.tolist(), "three_refit_H0_pF": z3.tolist(),
              "ablation": "Mpc=Msc=0 only; Mps and all other coefficients unchanged; no refit",
              "background": "same oracle 56-turn magnetic and ground projections as LAB43",
              "results": results}
    (HERE / "results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: {"cm": value["cm_components"],
                             "score_primary_CM": {m: v["primary_CM"]["total_error_relative"] for m, v in value["scores"].items()},
                             "score_secondary_CM": {m: v["secondary_CM"]["total_error_relative"] for m, v in value["scores"].items()}}
                      for key, value in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
