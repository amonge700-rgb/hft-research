"""Construct two passive 56-turn networks with the same six LF port coordinates."""
from __future__ import annotations

import hashlib
import json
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
from run import INTERIOR, PAIRS, PORT, S, modal_h, port_y  # noqa: E402

DT, F0, N = 5e-9, 1e5, 2000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    paths = [LAB61 / "Cturn_approx_56x56_F.csv", LAB61 / "Cnode_approx_58x58_F.csv",
             LAB61 / "approx_dab_80us.csv",
             WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_L56_100KHZ_20261020.csv",
             WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_R56_100KHZ_20261020.csv"]
    ct = np.loadtxt(paths[0], delimiter=",")
    cn = np.loadtxt(paths[1], delimiter=",")
    raw = np.loadtxt(paths[2], delimiter=",")
    l, r, _, a = matrices()
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0+k, turn0+k] = 0.5
            d[node0+k+1, turn0+k] = 0.5
    assert np.linalg.norm(d @ ct @ d.T - cn) < 1e-18
    hlf = modal_h(l, a)
    hmode = d.T @ hlf @ S
    candidates = [(i, j, -ct[i,j]) for i in range(56) for j in range(i+1,56)
                  if -ct[i,j] > 1e-13]
    edges = sorted(candidates, key=lambda x: x[2], reverse=True)[:120]
    assert len(edges) > 6
    # Each edge Laplacian is a passive capacitance and preserves ground row sums.
    projection = np.zeros((6, len(edges)))
    for col, (i, j, _) in enumerate(edges):
        q = hmode[i]-hmode[j]
        projection[:, col] = [(q[p]*q[qidx] * (2 if p != qidx else 1))
                              for p, qidx in PAIRS]
    # Normalize perturbations as fractions of each existing physical edge.
    caps = np.array([cap for _,_,cap in edges])
    aw = projection * (caps/1e-12)[None, :]
    u, sing, vt = np.linalg.svd(aw, full_matrices=False)
    rank = int(np.sum(sing > sing[0]*1e-10))
    assert rank >= 1 and rank < len(edges)

    seg = raw[-N-1:-1]
    v = np.fft.rfft(seg[:,1:5],axis=0)[1:41]/N
    observed = np.fft.rfft(seg[:,5:9],axis=0)[1:41]/N
    sh = np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1,41)])
    # Select a null direction that perturbs the h15 primary-CM current most.
    k = 14
    yn = a @ np.linalg.solve(r+sh[k]*l, a.T)+sh[k]*(cn+1e-14*np.eye(58))
    hdyn = np.zeros((58,4),dtype=complex)
    hdyn[PORT] = np.eye(4)
    hdyn[INTERIOR] = -np.linalg.solve(yn[np.ix_(INTERIOR,INTERIOR)],
                                      yn[np.ix_(INTERIOR,PORT)])
    ht = d.T @ hdyn
    cm = np.array([1.,1.,0.,0.])
    sensitivity = np.array([sh[k]*(cm@(ht[i]-ht[j]))*((ht[i]-ht[j])@v[k])*cap
                            for i,j,cap in edges])
    # Reduced SVD omits the large exact nullspace; project using the row basis.
    row_basis = vt[:rank]
    options = []
    for g in (sensitivity.real, sensitivity.imag):
        t = g-row_basis.T@(row_basis@g)
        if np.max(np.abs(t)):
            t /= np.max(np.abs(t))
        options.append(t)
    direction = max(options, key=lambda t: abs(np.dot(sensitivity,t)))
    assert np.max(np.abs(aw@direction)) < 1e-8

    baseline = np.array([port_y(s,l,r,cn+1e-14*np.eye(58),a)@vh for s,vh in zip(sh,v)])
    base_m = S.T@hlf.T@cn@hlf@S
    variants = {}
    for fraction in (0.1,0.5):
        delta = np.zeros((56,56))
        for t,(i,j,cap) in zip(direction,edges):
            change = fraction*t*cap
            delta[i,i] += change; delta[j,j] += change
            delta[i,j] -= change; delta[j,i] -= change
        c2 = ct+delta
        n2 = d@c2@d.T
        assert np.min(-c2[np.triu_indices(56,1)]) > -1e-18
        assert np.linalg.eigvalsh(c2)[0] > 0
        assert np.linalg.norm(c2.sum(axis=1)-ct.sum(axis=1)) < 1e-18
        m2 = S.T@hlf.T@n2@hlf@S
        response = np.array([port_y(s,l,r,n2+1e-14*np.eye(58),a)@vh for s,vh in zip(sh,v)])
        sl = slice(10,20)
        variants[str(fraction)] = {
            "changed_edge_count": int(np.count_nonzero(np.abs(fraction*direction*caps)>1e-18)),
            "max_relative_edge_change": float(np.max(np.abs(fraction*direction))),
            "max_abs_six_coordinate_change_pF": float(np.max(np.abs(m2-base_m))*1e12),
            "ground_row_sum_max_abs_change_F": float(np.max(np.abs(c2.sum(axis=1)-ct.sum(axis=1)))),
            "min_full_capacitance_eigen_F": float(np.linalg.eigvalsh(c2)[0]),
            "h11_20_port_response_change_mA": float(np.linalg.norm(response[sl]-baseline[sl])*1e3),
            "h11_20_reference_norm_mA": float(np.linalg.norm(observed[sl])*1e3),
            "h11_20_port_response_change_pct_of_observed": float(100*np.linalg.norm(response[sl]-baseline[sl])/np.linalg.norm(observed[sl])),
            "h15_primary_cm_response_change_mA": float(1e3*abs(cm@(response[k]-baseline[k]))),
        }
    output = {"status":"STRUCTURAL_COUNTEREXAMPLE_NOT_IDENTIFICATION",
              "input_sha256":{str(p):sha(p) for p in paths},
              "edge_candidate_count":len(edges),"projection_rank":rank,
              "projection_singular_values":sing.tolist(),
              "max_projection_null_residual":float(np.max(np.abs(aw@direction))),
              "variants":variants}
    (HERE/"results.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
