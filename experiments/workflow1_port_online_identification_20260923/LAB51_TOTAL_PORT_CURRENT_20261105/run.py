"""Archived H0-trained, H1-H3 frozen port-current comparison; no new simulation."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import PAIRS, S, basis, modal_h, port_y  # noqa: E402

FILES = {
    "H0": WF / "LAB38_FOUR_CURRENT_DAB_20261026/closedloop_80us_5ns_four_current.csv",
    "H1": WF / "LAB40_CROSS_OPERATING_DAB_20261026/closedloop_80us_5ns_four_current_bus90.csv",
    "H2": WF / "LAB42_CM_PAPER_PLAN_AUDIT_20261028/closedloop_80us_5ns_four_current_bus110.csv",
    "H3": WF / "LAB43_CM_POWER_CONDITION_20261028/closedloop_80us_5ns_four_current_power2.csv",
}
CHANNELS = {"four_terminal": np.eye(4),
            "primary_CM": np.array([[1., 1., 0., 0.]]),
            "secondary_CM": np.array([[0., 0., 1., 1.]]),
            "primary_DM": np.array([[1., -1., 0., 0.]]),
            "secondary_DM": np.array([[0., 0., 1., -1.]])}
BANDS = {"h1_20": slice(0, 20), "h1_5": slice(0, 5),
         "h6_10": slice(5, 10), "h11_20": slice(10, 20),
         "h21_40_out_of_band": slice(20, 40)}


def real_stack(x):
    return np.r_[x.real.reshape(-1, x.shape[-1]), x.imag.reshape(-1, x.shape[-1])]


def fit(design, target):
    x = real_stack(design)
    y = np.r_[target.real.ravel(), target.imag.ravel()]
    scale = np.linalg.norm(x, axis=0)
    assert np.all(scale > 0)
    xs = x / scale
    beta = np.linalg.lstsq(xs, y, rcond=None)[0] / scale
    sv = np.linalg.svd(xs, compute_uv=False)
    return beta, {"rank": int(np.linalg.matrix_rank(xs)),
                  "scaled_singular_values": sv.tolist(),
                  "scaled_condition_number": float(sv[0] / sv[-1])}


def score(obs, pred):
    e, ref = np.linalg.norm(obs-pred), np.linalg.norm(obs)
    return {"absolute_error_mA": float(e*1e3),
            "reference_norm_mA": float(ref*1e3),
            "relative_error_pct": float(100*e/ref) if ref else None}


def main():
    records = {}
    for name, path in FILES.items():
        x = np.loadtxt(path, delimiter=",")
        assert x.shape == (16001, 9) and np.isfinite(x).all(), (name, x.shape)
        dt = float(np.median(np.diff(x[:, 0])))
        assert abs(dt-5e-9) < 1e-12
        last = x[-2001:-1]
        records[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "v": np.fft.rfft(last[:, 1:5], axis=0)[1:41]/2000,
                         "obs": np.fft.rfft(last[:, 5:9], axis=0)[1:41]/2000}

    l, r, c_raw, a = matrices()
    c_full = c_raw + 1e-14*np.eye(58)
    c_ground = np.diag(c_full.sum(axis=1))
    hmap = modal_h(l, a)
    gport = hmap.T@c_ground@hmap
    mref = S.T@hmap.T@(c_full-c_ground)@hmap@S
    mref = (mref+mref.T)/2
    zref = np.array([mref[i, j] for i, j in PAIRS])/1e-12
    b = basis()
    sh, ym, yf = [], [], []
    for harmonic in range(1, 41):
        s = (1-np.exp(-2j*np.pi*harmonic*1e5*5e-9))/5e-9
        sh.append(s)
        ym.append(port_y(s, l, r, np.zeros_like(c_full), a))
        yf.append(port_y(s, l, r, c_full, a))
    sh, ym, yf = np.asarray(sh), np.asarray(ym), np.asarray(yf)
    for rec in records.values():
        v = rec["v"]
        rec["mag"] = np.einsum("hij,hj->hi", ym, v)
        rec["ground"] = sh[:, None]*np.einsum("ij,hj->hi", gport, v)
        rec["base"] = rec["mag"]+rec["ground"]
        rec["full"] = np.einsum("hij,hj->hi", yf, v)
        rec["design"] = np.stack([sh[:, None]*1e-12*np.einsum("ij,hj->hi", bj, v)
                                  for bj in b], axis=-1)
        rec["projected"] = rec["base"]+np.einsum("hij,j->hi", rec["design"], zref)

    train = records["H0"]
    y = train["obs"][:20]-train["base"][:20]
    z3, info3 = fit(train["design"][:20, :, :3], y)
    z6, info6 = fit(train["design"][:20], y)
    # Fixed-background A and B differ only in where the same background is subtracted.
    six_increment = np.einsum("hij,j->hi", train["design"][:20], z6)
    objective_a = np.linalg.norm(y-six_increment)
    objective_b = np.linalg.norm(train["obs"][:20]-(train["base"][:20]+six_increment))
    assert abs(objective_a-objective_b) < 1e-12

    x6 = real_stack(train["design"][:20])
    nuisance = np.stack((train["mag"][:20], train["ground"][:20]), axis=-1)
    q, _ = np.linalg.qr(real_stack(nuisance))
    residual_x = x6-q@(q.T@x6)
    colnorm = np.linalg.norm(x6, axis=0)
    conditional = residual_x/colnorm
    result = {
        "protocol": "Saved last 10 us, 5 ns BE, H0 h1-20 fit; H1-H3 frozen. No new DAB/COMSOL run.",
        "input_sha256": {name: rec["sha256"] for name, rec in records.items()},
        "teacher_matrix_sha256": {
            name: hashlib.sha256((WF/"LAB33_CLOSEDLOOP_4T_20261020"/name).read_bytes()).hexdigest()
            for name in ("LAB30_L56_100KHZ_20261020.csv",
                         "LAB30_R56_100KHZ_20261020.csv",
                         "LAB29_CNODE_IW56_20261020.csv")},
        "warning": "All three models use fixed teacher R/L and projected ground; this is an oracle-background numerical audit, not online hardware identification.",
        "fit": {"M1_diagonal3_pF": z3.tolist(), "M1_info": info3,
                "M2_six6_pF": z6.tolist(), "M2_info": info6,
                "projected_reference_pF": zref.tolist(),
                "fixed_background_A_B_objective_difference_A": float(abs(objective_a-objective_b)),
                "conditional_rank_after_mag_ground_scale_projection": int(np.linalg.matrix_rank(conditional)),
                "conditional_singular_values_after_mag_ground_scale_projection": np.linalg.svd(conditional, compute_uv=False).tolist(),
                "per_coefficient_retained_fraction": (np.linalg.norm(residual_x, axis=0)/colnorm).tolist()},
        "scores": {}}
    for name, rec in records.items():
        pred = {"M0_RL_ground": rec["base"],
                "M1_diagonal3": rec["base"]+np.einsum("hij,j->hi", rec["design"][:, :, :3], z3),
                "M2_six6": rec["base"]+np.einsum("hij,j->hi", rec["design"], z6),
                "projected_reference_audit": rec["projected"],
                "full_teacher_replay_audit": rec["full"]}
        result["scores"][name] = {}
        for band, sl in BANDS.items():
            obs = rec["obs"][sl]
            result["scores"][name][band] = {}
            result["scores"][name][band]["fixed_projection_vs_full_teacher_audit"] = {
                channel: score(rec["full"][sl]@transform.T,
                               rec["projected"][sl]@transform.T)
                for channel, transform in CHANNELS.items()}
            for label, p in pred.items():
                d = {channel: score(obs@transform.T, p[sl]@transform.T)
                     for channel, transform in CHANNELS.items()}
                d["increment_vs_fixed_background"] = score(obs-rec["base"][sl],
                                                           p[sl]-rec["base"][sl])
                result["scores"][name][band][label] = d
    assert result["scores"]["H0"]["h1_20"]["M2_six6"]["four_terminal"]["relative_error_pct"] < 0.3
    (HERE/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in FILES:
        row = result["scores"][name]["h1_20"]
        print(name, {label: {channel: round(d[channel]["relative_error_pct"], 3)
                             for channel in ("four_terminal", "primary_CM", "secondary_CM", "increment_vs_fixed_background")}
                     for label, d in row.items() if label != "fixed_projection_vs_full_teacher_audit"})


if __name__ == "__main__":
    main()
