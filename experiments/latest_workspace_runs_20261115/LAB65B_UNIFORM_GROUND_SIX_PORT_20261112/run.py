"""One predeclared eight-parameter H0 test: six terminal C + two uniform turn-ground totals."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\高频变压器")
WF = ROOT / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
LAB61 = ROOT / "LAB61_APPROX_PROTOTYPE_DAB_20261112"
LAB62 = ROOT / "LAB62B_RLC_ON_LAB61_20261112"
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import PAIRS, S, basis, modal_h, port_y  # noqa: E402

DT, F0, N = 5e-9, 1e5, 2000
BOUNDS = (np.log(1.), np.log(10000.))  # 1 pF to 10 nF; diagnostic bounds, not measured priors


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def realify(x: np.ndarray, ncols: int | None = None) -> np.ndarray:
    return np.r_[x.real.reshape(-1, ncols) if ncols else x.real.ravel(),
                 x.imag.reshape(-1, ncols) if ncols else x.imag.ravel()]


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xr, yr = realify(x, 6), realify(y)
    scale = np.linalg.norm(xr, axis=0)
    z = np.linalg.lstsq(xr/scale, yr, rcond=None)[0]/scale
    return z, yr-xr@z


def main() -> None:
    lpath = WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_L56_100KHZ_20261020.csv"
    rpath = WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_R56_100KHZ_20261020.csv"
    wavepath = LAB61 / "approx_dab_80us.csv"
    oldpath = LAB62 / "results.json"
    l, r, _, a = matrices()
    raw = np.loadtxt(wavepath, delimiter=",")
    assert raw.shape == (16001, 9) and np.max(abs(np.diff(raw[:,0])-DT)) < 1e-12
    seg = raw[-N-1:-1]
    v = np.fft.rfft(seg[:,1:5],axis=0)[1:41]/N
    obs = np.fft.rfft(seg[:,5:9],axis=0)[1:41]/N
    s = np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1,41)])
    bb = basis()
    design = np.stack([sh*1e-12*np.stack([bj@vh for bj in bb],axis=-1)
                       for sh,vh in zip(s,v)],axis=0)
    d = np.zeros((58,56))
    for node0, turn0 in ((0,0),(29,28)):
        for k in range(28):
            d[node0+k,turn0+k] = d[node0+k+1,turn0+k] = 0.5
    cache: dict[tuple[float,float],tuple[float,np.ndarray,np.ndarray,np.ndarray]] = {}

    def evaluate(q: np.ndarray):
        key = tuple(np.round(q, 10))
        if key in cache:
            return cache[key]
        if np.any(q < BOUNDS[0]) or np.any(q > BOUNDS[1]):
            return (float("inf"), np.zeros(6), np.zeros_like(obs), np.zeros(160))
        cp, cs = np.exp(q)*1e-12
        cturn_g = np.diag(np.r_[np.full(28,cp/28),np.full(28,cs/28)])
        cnode_g = d@cturn_g@d.T+1e-14*np.eye(58)
        base = np.array([port_y(sh,l,r,cnode_g,a)@vh for sh,vh in zip(s,v)])
        z, residual = fit(design[:20], (obs-base)[:20])
        pred = base+np.einsum("hij,j->hi",design,z)
        value = float(residual@residual)
        cache[key] = (value,z,pred,residual)
        return cache[key]

    grid = np.log(np.array([1.,10.,100.,1000.,10000.]))
    starts = sorted((np.array([p,sv]) for p in grid for sv in grid),
                    key=lambda q:evaluate(q)[0])[:3]
    results = []
    moves = np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])
    for start in starts:
        q = start.copy()
        for step in (1.,.5,.2,.1,.05,.02,.01,.005,.002,.001):
            for _ in range(20):
                options = [q] + [q+step*move for move in moves]
                best = min(options,key=lambda qq:evaluate(qq)[0])
                if np.array_equal(best,q):
                    break
                q = best
        results.append((q,evaluate(q)))
    q, (cost,z,pred,residual) = min(results,key=lambda item:item[1][0])
    assert np.isfinite(cost)
    old = json.loads(oldpath.read_text(encoding="utf-8"))
    old_high = old["scores"]["A0_fixed"]["h11_20_in_fit"]["four"]["relative_pct"]
    base_at_best = pred-np.einsum("hij,j->hi",design,z)
    z_low,_ = fit(design[:10],(obs-base_at_best)[:10])
    z_high,_ = fit(design[10:20],(obs-base_at_best)[10:20])
    cross_high = base_at_best[10:20]+np.einsum("hij,j->hi",design[10:20],z_low)
    cross_low = base_at_best[:10]+np.einsum("hij,j->hi",design[:10],z_high)
    def scores(sl: slice) -> dict:
        den = np.linalg.norm(obs[sl]); num = np.linalg.norm(obs[sl]-pred[sl])
        return {"absolute_mA":float(num*1e3),"reference_mA":float(den*1e3),
                "relative_pct":float(100*num/den)}
    # Full local Jacobian: six pF coefficients + two log-ground totals.
    e = 1e-4
    dg = np.stack([(evaluate(q+e*np.eye(2)[k])[2][:20]-pred[:20])/e for k in range(2)],axis=-1)
    jac = np.concatenate((design[:20],dg),axis=-1)
    jr = realify(jac,8)
    scale = np.linalg.norm(jr,axis=0)
    sv = np.linalg.svd(jr/scale,compute_uv=False)
    m = np.zeros((3,3))
    for zk,(i,j) in zip(z,PAIRS):
        m[i,j] = m[j,i] = zk
    # The conditional LF projection of the resulting ground is report-only.
    h = modal_h(l,a)
    cp,cs = np.exp(q)*1e-12
    ground_node = d@np.diag(np.r_[np.full(28,cp/28),np.full(28,cs/28)])@d.T
    ground_port = h.T@ground_node@h
    teacher_ground = json.loads((LAB61/"capacitance_summary.json").read_text(encoding="utf-8"))
    result = {
        "status":"H0_STRUCTURAL_FIT_ONLY_NOT_INDEPENDENT_VALIDATION",
        "model":"fixed 56-turn R/L + uniform per-turn ground Cp/Cs + six terminal modal C",
        "input_sha256":{str(p):sha(p) for p in (lpath,rpath,wavepath,oldpath)},
        "ground_parameter_bounds_pF":[1,10000],
        "searched_grid_starts_pF":[np.exp(x).tolist() for x in starts],
        "local_minima":[{"ground_pF":np.exp(x).tolist(),"cost":float(y[0])} for x,y in results],
        "ground_total_pF":np.exp(q).tolist(),
        "teacher_ground_totals_audit_only_pF":[teacher_ground["Cp_ground_F"]*1e12,
                                                teacher_ground["Cs_ground_F"]*1e12],
        "ground_relative_error_vs_teacher_pct":((np.exp(q)-np.array([
            teacher_ground["Cp_ground_F"]*1e12,teacher_ground["Cs_ground_F"]*1e12]))/
            np.array([teacher_ground["Cp_ground_F"]*1e12,
                      teacher_ground["Cs_ground_F"]*1e12])*100).tolist(),
        "six_C_pF":z.tolist(),
        "six_C_fixed_ground_low_band_only_pF":z_low.tolist(),
        "six_C_fixed_ground_high_band_only_pF":z_high.tolist(),
        "fixed_ground_low_to_high_error_pct":float(100*np.linalg.norm(obs[10:20]-cross_high)/np.linalg.norm(obs[10:20])),
        "fixed_ground_high_to_low_error_pct":float(100*np.linalg.norm(obs[:10]-cross_low)/np.linalg.norm(obs[:10])),
        "six_C_energy_eigen_pF":np.linalg.eigvalsh(m).tolist(),
        "ground_port_trace_pF":float(np.trace(ground_port)*1e12),
        "scores":{"h1_10":scores(slice(0,10)),"h11_20":scores(slice(10,20)),
                  "h1_20":scores(slice(0,20)),"h21_40":scores(slice(20,40))},
        "old_A0_h11_20_pct":old_high,
        "jacobian_rank":int(np.linalg.matrix_rank(jr/scale)),
        "jacobian_singular_values":sv.tolist(),
        "jacobian_condition":float(sv[0]/sv[-1]),
        "evaluations":len(cache),
    }
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    with (HERE/"per_harmonic.csv").open("w",newline="",encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["harmonic","frequency_Hz","reference_four_norm_mA","prediction_four_error_mA"])
        for k in range(40):
            w.writerow([k+1,(k+1)*F0,1e3*np.linalg.norm(obs[k]),1e3*np.linalg.norm(obs[k]-pred[k])])
    print(json.dumps({"ground_pF":result["ground_total_pF"],"M_eig_pF":result["six_C_energy_eigen_pF"],
                      "scores":result["scores"],"rank":result["jacobian_rank"],
                      "condition":result["jacobian_condition"],"local_minima":result["local_minima"],
                      "evaluations":len(cache)},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
