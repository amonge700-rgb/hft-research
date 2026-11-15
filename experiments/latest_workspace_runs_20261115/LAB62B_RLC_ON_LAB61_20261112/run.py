"""One-condition audit of the updated LAB61 teacher; never uses teacher C in fitting."""
from __future__ import annotations

import hashlib
import json
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\高频变压器")
WF = ROOT / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
LAB61 = ROOT / "LAB61_APPROX_PROTOTYPE_DAB_20261112"
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import PAIRS, S, basis, matrix_from_z, modal_h, port_y  # noqa: E402

DT = 5e-9
N = 2000
F0 = 1e5
D = np.array([[1., -1., 0., 0.], [0., 0., 1., -1.]])
CHANNELS = {"four": np.eye(4), "pCM": np.array([[1., 1., 0., 0.]]),
            "sCM": np.array([[0., 0., 1., 1.]]),
            "pDM": D[:1], "sDM": D[1:]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(x, y):
    xr = np.r_[x.real.reshape(-1, x.shape[-1]), x.imag.reshape(-1, x.shape[-1])]
    yr = np.r_[y.real.ravel(), y.imag.ravel()]
    scale = np.linalg.norm(xr, axis=0)
    assert np.all(scale > 0)
    xs = xr / scale
    z = np.linalg.lstsq(xs, yr, rcond=None)[0] / scale
    sv = np.linalg.svd(xs, compute_uv=False)
    return z, sv


def err(obs, pred, sl):
    result = {}
    for key, channel in CHANNELS.items():
        a = obs[sl] @ channel.T
        b = pred[sl] @ channel.T
        denom = np.linalg.norm(a)
        result[key] = {"absolute_mA": float(1e3*np.linalg.norm(a-b)),
                       "reference_mA": float(1e3*denom),
                       "relative_pct": float(100*np.linalg.norm(a-b)/denom) if denom else None}
    return result


def data(path, cnode, l, r, incidence):
    raw = np.loadtxt(path, delimiter=",")
    assert raw.shape == (16001, 9) and np.isfinite(raw).all()
    assert np.max(np.abs(np.diff(raw[:, 0])-DT)) < 1e-12
    seg = raw[-N-1:-1]
    v = np.fft.rfft(seg[:, 1:5], axis=0)[1:41]/N
    obs = np.fft.rfft(seg[:, 5:9], axis=0)[1:41]/N
    cfull = cnode + 1e-14*np.eye(58)
    cground = np.diag(cfull.sum(axis=1))
    hmap = modal_h(l, incidence)
    assert np.max(np.abs(hmap @ np.ones(4)-np.ones(58))) < 1e-7
    gport = hmap.T @ cground @ hmap
    mref = S.T @ hmap.T @ (cfull-cground) @ hmap @ S
    mref = (mref+mref.T)/2
    zref = np.array([mref[i, j] for i, j in PAIRS])/1e-12
    bb = basis()
    sh = np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1, 41)])
    ym = np.array([port_y(s, l, r, np.zeros_like(cfull), incidence) for s in sh])
    mag = np.einsum("hij,hj->hi", ym, v)
    ground = sh[:, None]*np.einsum("ij,hj->hi", gport, v)
    design = np.stack([sh[:, None]*1e-12*np.einsum("ij,hj->hi", bj, v) for bj in bb], axis=-1)
    full = np.einsum("hij,hj->hi",
                     np.array([port_y(s, l, r, cfull, incidence) for s in sh]), v)
    return dict(v=v, obs=obs, sh=sh, ym=ym, mag=mag, ground=ground,
                design=design, full=full, zref=zref, mref=mref)


def joint_rl_fit(rec, lp0, rp0):
    """Profile six linear C coordinates while fitting five physical port-R/L coordinates."""
    chol = np.linalg.cholesky(lp0)
    x = rec["design"][:20]
    y = rec["obs"][:20]-rec["ground"][:20]

    def port_matrices(q):
        a = np.array([[np.exp(q[0]), 0.], [q[2], np.exp(q[1])]])
        lc = chol @ a
        lport = lc @ lc.T
        er = np.diag(np.exp(q[3:5]))
        rport = er @ rp0 @ er
        return lport, rport

    def magnetic(q):
        lport, rport = port_matrices(q)
        ym = np.array([D.T @ np.linalg.solve(rport+s*lport, D) for s in rec["sh"]])
        return np.einsum("hij,hj->hi", ym, rec["v"])

    def profile(q):
        mag = magnetic(q)
        z, _ = fit(x, y-mag[:20])
        pred = mag+rec["ground"]+np.einsum("hij,j->hi", rec["design"], z)
        rr = (rec["obs"]-pred)[:20]
        return z, pred, np.r_[rr.real.ravel(), rr.imag.ravel()]

    q = np.zeros(5)
    history = []
    for _ in range(30):
        z, pred, residual = profile(q)
        cost = float(residual @ residual)
        history.append(cost)
        jac = np.column_stack([(profile(q+1e-5*np.eye(5)[k])[2]-residual)/1e-5
                               for k in range(5)])
        scale = np.maximum(np.linalg.norm(jac, axis=0), 1e-20)
        step = np.linalg.lstsq(jac/scale, -residual, rcond=1e-10)[0]/scale
        step *= min(1., 0.15/max(np.max(np.abs(step)), 1e-30))
        improved = False
        for alpha in (1., .5, .25, .1, .03):
            trial = q+alpha*step
            if np.max(np.abs(trial)) > 2:
                continue
            trial_cost = float(profile(trial)[2] @ profile(trial)[2])
            if trial_cost < cost*(1-1e-12):
                q = trial
                improved = True
                break
        if not improved or np.max(np.abs(alpha*step)) < 1e-7:
            break

    z, pred, residual = profile(q)
    lport, rport = port_matrices(q)
    # Full local Jacobian, with dimensionless R/L coordinates and pF C coordinates.
    mag0 = magnetic(q)[:20]
    jrl = np.stack([(magnetic(q+1e-5*np.eye(5)[k])[:20]-mag0)/1e-5
                    for k in range(5)], axis=-1)
    j = np.concatenate((x, jrl), axis=-1)
    jr = np.r_[j.real.reshape(-1, 11), j.imag.reshape(-1, 11)]
    colnorm = np.linalg.norm(jr, axis=0)
    sv = np.linalg.svd(jr/colnorm, compute_uv=False)
    return pred, {"q": q.tolist(), "z_pF": z.tolist(),
                  "Lport_H": lport.tolist(), "Rport_ohm": rport.tolist(),
                  "M_eigen_pF": np.linalg.eigvalsh(matrix_from_z(z)).tolist(),
                  "L_eigen_H": np.linalg.eigvalsh(lport).tolist(),
                  "joint_scaled_singular_values": sv.tolist(),
                  "joint_scaled_condition": float(sv[0]/sv[-1]),
                  "joint_rank": int(np.linalg.matrix_rank(jr/colnorm)),
                  "iterations": len(history), "initial_cost_A2": history[0],
                  "final_cost_A2": float(residual @ residual)}


def main():
    l, r, cold, incidence = matrices()
    cnew_path = LAB61 / "Cnode_approx_58x58_F.csv"
    new_path = LAB61 / "approx_dab_80us.csv"
    old_path = WF / "LAB38_FOUR_CURRENT_DAB_20261026/closedloop_80us_5ns_four_current.csv"
    old_json = WF / "LAB51_TOTAL_PORT_CURRENT_20261105/results.json"
    old = data(old_path, cold, l, r, incidence)
    old_z, _ = fit(old["design"][:20], (old["obs"]-old["mag"]-old["ground"])[:20])
    archived_z = np.array(json.loads(old_json.read_text(encoding="utf-8"))["fit"]["M2_six6_pF"])
    old_replay_max_pF = float(np.max(np.abs(old_z-archived_z)))
    assert old_replay_max_pF < 1e-6, old_replay_max_pF

    new = data(new_path, np.loadtxt(cnew_path, delimiter=","), l, r, incidence)
    y = (new["obs"]-new["mag"]-new["ground"])[:20]
    x = new["design"][:20]
    z0, sv0 = fit(x, y)
    z_high, _ = fit(new["design"][10:20],
                    (new["obs"]-new["mag"]-new["ground"])[10:20])
    x1 = np.concatenate((x, new["mag"][:20, :, None]), axis=2)
    p1, sv1 = fit(x1, y)
    pred = {"A0_fixed": new["mag"]+new["ground"]+np.einsum("hij,j->hi", new["design"], z0),
            "highband_in_sample_diagnostic": new["mag"]+new["ground"]+np.einsum("hij,j->hi", new["design"], z_high),
            "A1_gamma": new["mag"]*(1+p1[-1])+new["ground"]+np.einsum("hij,j->hi", new["design"], p1[:6]),
            "projected_reference": new["mag"]+new["ground"]+np.einsum("hij,j->hi", new["design"], new["zref"]),
            "full_teacher_replay": new["full"]}

    bturn = np.zeros((56, 2))
    bturn[:28, 0] = 1
    bturn[28:, 1] = 1
    lp = bturn.T @ l @ bturn
    rp = bturn.T @ r @ bturn
    ylo = np.array([D.T @ np.linalg.solve(rp+s*lp, D) for s in new["sh"]])
    low_order_relative = float(np.linalg.norm(ylo-new["ym"])/np.linalg.norm(new["ym"]))
    gate = low_order_relative < 1e-8
    b_detail = None
    if gate:
        pred["B_joint_RL"] , b_detail = joint_rl_fit(new, lp, rp)
    result = {
        "status": "H0_ONLY_NO_CROSS_CONDITION_VALIDATION",
        "input_sha256": {str(p): sha(p) for p in [cnew_path, new_path, old_path, old_json,
                                                     WF/"LAB33_CLOSEDLOOP_4T_20261020/LAB30_L56_100KHZ_20261020.csv",
                                                     WF/"LAB33_CLOSEDLOOP_4T_20261020/LAB30_R56_100KHZ_20261020.csv"]},
        "old_LAB51_replay_max_abs_pF": old_replay_max_pF,
        "low_order_RL_vs_56turn_magnetic_relative_error": low_order_relative,
        "low_order_RL_gate_pass": gate,
        "nominal_Lport_H": lp.tolist(), "nominal_Rport_ohm": rp.tolist(),
        "A0_z_pF": z0.tolist(), "A0_singular_values_normalized": (sv0/sv0[0]).tolist(),
        "highband_in_sample_z_pF": z_high.tolist(),
        "highband_in_sample_M_eigen_pF": np.linalg.eigvalsh(matrix_from_z(z_high)).tolist(),
        "A1_z_pF": p1[:6].tolist(), "A1_gamma": float(p1[-1]),
        "A1_singular_values_normalized": (sv1/sv1[0]).tolist(),
        "reference_z_pF_conditional_H": new["zref"].tolist(),
        "A0_M_eigen_pF": np.linalg.eigvalsh(matrix_from_z(z0)).tolist(),
        "A1_M_eigen_pF": np.linalg.eigvalsh(matrix_from_z(p1[:6])).tolist(),
        "B_joint_RL": b_detail,
        "scores": {name: {"h1_20_fit": err(new["obs"], value, slice(0,20)),
                           "h11_20_in_fit": err(new["obs"], value, slice(10,20)),
                           "h21_40_out_of_band": err(new["obs"], value, slice(20,40))}
                   for name, value in pred.items()}
    }
    (HERE/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE/"per_harmonic.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["harmonic", "frequency_Hz", "observed_four_norm_mA",
                         "A0_four_abs_error_mA", "A1_four_abs_error_mA",
                         "B_four_abs_error_mA", "full_teacher_four_abs_error_mA"])
        for h in range(40):
            writer.writerow([h+1, (h+1)*F0, 1e3*np.linalg.norm(new["obs"][h]),
                             *[1e3*np.linalg.norm(new["obs"][h]-pred[key][h])
                               for key in ("A0_fixed", "A1_gamma", "B_joint_RL",
                                           "full_teacher_replay")]])
    print(json.dumps({"old_replay_pF": old_replay_max_pF,
                      "RL_port_relative": low_order_relative,
                      "A0_z_pF": z0.tolist(), "A0_M_eigen_pF": result["A0_M_eigen_pF"],
                      "A0_fit_pct": result["scores"]["A0_fixed"]["h1_20_fit"]["four"]["relative_pct"],
                      "A0_high_pct": result["scores"]["A0_fixed"]["h11_20_in_fit"]["four"]["relative_pct"],
                      "A1_gamma": p1[-1]}, indent=2))


if __name__ == "__main__":
    main()
