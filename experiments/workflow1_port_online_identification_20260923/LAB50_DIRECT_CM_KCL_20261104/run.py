"""Audit saved four-terminal PWM records and fit a direct three-coefficient CM model.

No new DAB/COMSOL run. Internal currents are reconstructed from teacher matrices,
not loaded from a saved internal-current measurement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import INTERIOR, PORT, basis, modal_h, port_y  # noqa: E402

FILES = {
    "H0": "LAB38_FOUR_CURRENT_DAB_20261026/closedloop_80us_5ns_four_current.csv",
    "H1": "LAB40_CROSS_OPERATING_DAB_20261026/closedloop_80us_5ns_four_current_bus90.csv",
    "H2": "LAB42_CM_PAPER_PLAN_AUDIT_20261028/closedloop_80us_5ns_four_current_bus110.csv",
    "H3": "LAB43_CM_POWER_CONDITION_20261028/closedloop_80us_5ns_four_current_power2.csv",
    "SPS48": "LAB48_TPS_MATCHED_DEADTIME_20261101/sps_80us.csv",
    "TPS48": "LAB48_TPS_MATCHED_DEADTIME_20261101/tps_80us.csv",
    "TPS48_bus110": "LAB48_TPS_MATCHED_DEADTIME_20261101/tps_bus110_80us.csv",
}
N = 2000
HARM = range(1, 21)
T = np.array([[1., -1., 0., 0.], [0., 0., 1., -1.],
              [.5, .5, -.5, -.5]])
P = np.array([1., 1., 0., 0.])
S = np.array([0., 0., 1., 1.])
B = basis()


def norm(x):
    return float(np.linalg.norm(x))


def json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"Cannot serialize {type(x).__name__}")


def relative(obs, pred):
    return norm(obs-pred)/norm(obs)


def record(relpath):
    path = WF/relpath
    x = np.loadtxt(path, delimiter=",")
    assert x.shape == (16001, 9) and np.isfinite(x).all(), (path, x.shape)
    dt = float(np.median(np.diff(x[:, 0])))
    assert abs(dt-5e-9) < 1e-12
    last = x[-N-1:-1]
    cm_p = last[:, 5]+last[:, 6]
    cm_s = last[:, 7]+last[:, 8]
    residual = cm_p+cm_s
    return {"hash": hashlib.sha256(path.read_bytes()).hexdigest(),
            "last": last, "v": np.fft.rfft(last[:, 1:5], axis=0)/N,
            "i": np.fft.rfft(last[:, 5:9], axis=0)/N,
            "dt": dt,
            "time": {"p_CM_rms_mA": float(np.sqrt(np.mean(cm_p**2))*1e3),
                     "s_CM_rms_mA": float(np.sqrt(np.mean(cm_s**2))*1e3),
                     "KCL_rms_mA": float(np.sqrt(np.mean(residual**2))*1e3),
                     "KCL_peak_mA": float(np.max(np.abs(residual))*1e3),
                     "KCL_over_p_CM_rms": float(norm(residual)/norm(cm_p))}}


def nodal_replay(s, vp, l, r, c, a):
    y = a@np.linalg.solve(r+s*l, a.T)+s*c
    vi = -np.linalg.solve(y[np.ix_(INTERIOR, INTERIOR)],
                          y[np.ix_(INTERIOR, PORT)]@vp)
    vn = np.empty(58, dtype=complex)
    vn[PORT], vn[INTERIOR] = vp, vi
    return vn, (y@vn)[PORT]


def teacher(rec, l, r, c, cg, cm, a, gport):
    keys = ("mag", "gproj", "gp", "gs", "cross", "cross_s", "full",
            "noground", "cross_ng", "d6", "d3")
    out = {key: [] for key in keys}
    for h in HARM:
        s = (1-np.exp(-2j*np.pi*h*1e5*rec["dt"]))/rec["dt"]
        vp = rec["v"][h]
        vn, full = nodal_replay(s, vp, l, r, c, a)
        vn_ng, no_ground = nodal_replay(s, vp, l, r, cm, a)
        cross_nodes, ground_nodes = s*(cm@vn), s*(cg@vn)
        out["mag"].append(port_y(s, l, r, np.zeros_like(c), a)@vp)
        out["gproj"].append(s*gport@vp)
        out["gp"].append(ground_nodes[:29].sum())
        out["gs"].append(ground_nodes[29:].sum())
        out["cross"].append(cross_nodes[:29].sum())
        out["cross_s"].append(cross_nodes[29:].sum())
        out["full"].append(full)
        out["noground"].append(no_ground)
        out["cross_ng"].append((s*(cm@vn_ng))[:29].sum())
        out["d6"].append(np.stack([s*1e-12*b@vp for b in B], axis=-1))
        out["d3"].append(s*1e-12*(T@vp))
    return {key: np.asarray(values) for key, values in out.items()}


def least_squares(design, target):
    x = np.r_[design.real.reshape(-1, design.shape[-1]),
              design.imag.reshape(-1, design.shape[-1])]
    y = np.r_[target.real.ravel(), target.imag.ravel()]
    scale = np.linalg.norm(x, axis=0)
    assert np.all(scale > 0)
    xs = x/scale
    sv = np.linalg.svd(xs, compute_uv=False)
    z = np.linalg.lstsq(xs, y, rcond=None)[0]/scale
    return z, {"rank": int(np.linalg.matrix_rank(xs)),
               "scaled_singular_values": sv.tolist(),
               "scaled_condition_number": float(sv[0]/sv[-1])}


def score(obs, pred):
    return {"absolute_error_mA": norm(obs-pred)*1e3,
            "relative_error_pct": relative(obs, pred)*100,
            "observed_norm_mA": norm(obs)*1e3}


def fit_and_score(train, cases, records, teachers):
    rec, model = records[train], teachers[train]
    obs = rec["i"][1:21]
    gp = model["gproj"]@P
    z_direct, i_direct = least_squares(model["d3"], obs@P-gp)
    z_raw, i_raw = least_squares(model["d3"], obs@P)
    base = model["mag"]+model["gproj"]
    z_six, i_six = least_squares(model["d6"], obs-base)
    z_diag, i_diag = least_squares(model["d6"][:, :, :3], obs-base)
    fits = {"direct3_oracle_ground": {"z_pF_Mpc_Msc_Mcc": z_direct.tolist(), **i_direct},
            "direct3_raw": {"z_pF_Mpc_Msc_Mcc": z_raw.tolist(), **i_raw},
            "six6_oracle_background": {"z_pF": z_six.tolist(), **i_six},
            "diagonal3_oracle_background": {"z_pF_Mpp_Mss_Mcc": z_diag.tolist(), **i_diag}}
    all_scores = {}
    for name in cases:
        rec, model = records[name], teachers[name]
        obs = rec["i"][1:21]
        b = model["mag"]+model["gproj"]
        cross = model["d3"]@z_direct
        predictions = {
            "direct3_oracle_ground": (model["gproj"]@P+cross,
                                      model["gproj"]@S-cross),
            "direct3_raw": (model["d3"]@z_raw, -(model["d3"]@z_raw)),
        }
        for label, z, design in (("six6_oracle_background", z_six, model["d6"]),
                                 ("diagonal3_oracle_background", z_diag,
                                  model["d6"][:, :, :3])):
            pred = b+np.einsum("hij,j->hi", design, z)
            predictions[label] = (pred@P, pred@S)
        all_scores[name] = {label: {"primary_CM": score(obs@P, pp),
                                     "secondary_CM": score(obs@S, ss)}
                            for label, (pp, ss) in predictions.items()}
    parts = teachers[train]["d3"]*z_direct[None, :]
    pn = np.linalg.norm(parts, axis=0)
    return {"training": train, "fits": fits, "scores": all_scores,
            "training_component_norms_mA_Mpc_Msc_Mcc": (pn*1e3).tolist(),
            "training_CM_cancellation_ratio": float(norm(parts.sum(axis=1))/pn.sum())}


def make_plots(records, results):
    h0 = records["H0"]["last"]
    t = (h0[:, 0]-h0[0, 0])*1e6
    ip = (h0[:, 5]+h0[:, 6])*1e3
    isneg = -(h0[:, 7]+h0[:, 8])*1e3
    fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.5), sharex=True)
    ax[0].plot(t, ip, label=r"$i_{\Sigma p}$", lw=1)
    ax[0].plot(t, isneg, label=r"$-i_{\Sigma s}$", lw=1)
    ax[0].set_ylabel("CM current (mA)")
    ax[0].legend(frameon=False, ncol=2)
    ax[1].plot(t, ip-isneg, color="#ad492f", lw=1)
    ax[1].set_ylabel(r"$r_{\mathrm{KCL}}$ (mA)")
    ax[1].set_xlabel("Time within final PWM period (µs)")
    for a in ax:
        a.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(HERE/"figure_H0_KCL.png", dpi=200)
    plt.close(fig)

    labels = ["H2", "H3", "SPS48", "TPS48_bus110"]
    protocols = [results["H0_protocol"], results["H0_protocol"],
                 results["TPS48_protocol"], results["TPS48_protocol"]]
    models = ["direct3_oracle_ground", "six6_oracle_background",
              "diagonal3_oracle_background", "direct3_raw"]
    fig, ax = plt.subplots(2, 1, figsize=(8.0, 5.1), sharex=True)
    x = np.arange(len(labels))
    for k, side in enumerate(("primary_CM", "secondary_CM")):
        for j, name in enumerate(models):
            val = [run["scores"][label][name][side]["relative_error_pct"]
                   for label, run in zip(labels, protocols)]
            ax[k].bar(x+(j-1.5)*.18, val, width=.17,
                      label=name.replace("_", " "))
        ax[k].set_ylabel(side.replace("_", " ")+" error (%)")
        ax[k].grid(axis="y", alpha=.2)
    ax[1].set_xticks(x, labels)
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE/"figure_frozen_CM_error.png", dpi=200)
    plt.close(fig)


def main():
    records = {name: record(relpath) for name, relpath in FILES.items()}
    l, r, c_raw, a = matrices()
    c = c_raw+1e-14*np.eye(58)  # Match archived solver stabilization.
    cg = np.diag(c.sum(axis=1))
    cm = c-cg
    hmap = modal_h(l, a)
    gport = hmap.T@cg@hmap
    teachers = {name: teacher(rec, l, r, c, cg, cm, a, gport)
                for name, rec in records.items()}
    audits = {}
    for name, rec in records.items():
        tr = teachers[name]
        obs = rec["i"][1:21]
        cross, gp, gs = tr["cross"], tr["gp"], tr["gs"]
        audits[name] = {
            "time_domain": rec["time"],
            "full_teacher_replay_four_current_error_pct": relative(obs, tr["full"])*100,
            "teacher_primary_balance_error_pct": relative(tr["full"]@P, cross+gp)*100,
            "teacher_secondary_balance_error_pct": relative(tr["full"]@S, -cross+gs)*100,
            "teacher_cross_antisymmetry_pct": norm(cross+tr["cross_s"])/norm(cross)*100,
            "observed_KCL_vs_dynamic_teacher_ground_error_pct":
                relative(obs@(P+S), gp+gs)*100,
            "observed_primary_CM_vs_teacher_cross_plus_ground_error_pct":
                relative(obs@P, cross+gp)*100,
            "dynamic_ground_primary_norm_over_observed_CM": norm(gp)/norm(obs@P),
            "projected_ground_primary_error_vs_dynamic_pct":
                relative(gp, tr["gproj"]@P)*100,
            "zero_ground_replay_KCL_over_primary_CM":
                norm(tr["noground"]@(P+S))/norm(tr["noground"]@P),
            "zero_ground_replay_primary_CM_vs_cross_error_pct":
                relative(tr["noground"]@P, tr["cross_ng"])*100,
        }
    results = {
        "protocol": "Saved 70-80 us period, 5 ns step, h1-20 (0.1-2.0 MHz); no new DAB or COMSOL run.",
        "source_sha256": {name: rec["hash"] for name, rec in records.items()},
        "teacher_matrix_sha256": {
            name: hashlib.sha256((WF/"LAB33_CLOSEDLOOP_4T_20261020"/name).read_bytes()).hexdigest()
            for name in ("LAB30_L56_100KHZ_20261020.csv",
                         "LAB30_R56_100KHZ_20261020.csv",
                         "LAB29_CNODE_IW56_20261020.csv")},
        "internal_current_note": "Not logged. Dynamic 56-turn nodal voltages and branch displacement currents are reconstructed using teacher R/L/C and observed terminal-voltage harmonics.",
        "background_note": "Ground terms are oracle model quantities, not independently calibrated hardware measurements. Zero-ground case is voltage-driven network replay, not a new closed-loop waveform.",
        "audits": audits,
        "H0_protocol": fit_and_score("H0", ("H0", "H1", "H2", "H3"), records, teachers),
        "TPS48_protocol": fit_and_score("TPS48", ("TPS48", "SPS48", "TPS48_bus110"), records, teachers),
    }
    make_plots(records, results)
    (HERE/"results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=json_value),
        encoding="utf-8")
    print(json.dumps({"H0_fit": results["H0_protocol"]["fits"],
                      "H2": results["H0_protocol"]["scores"]["H2"],
                      "H3": results["H0_protocol"]["scores"]["H3"],
                      "TPS48_holdout": results["TPS48_protocol"]["scores"]["TPS48_bus110"]},
                     ensure_ascii=False, indent=2, default=json_value))


if __name__ == "__main__":
    main()
