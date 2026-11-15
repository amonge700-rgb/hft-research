"""Oracle-shape diagnostic only: teacher turn-ground pattern + six fitted terminal C."""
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
LAB65 = ROOT / "LAB65B_UNIFORM_GROUND_SIX_PORT_20261112"
sys.path[:0] = [str(WF/"LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF/"LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import PAIRS, basis, port_y  # noqa: E402

DT,F0,N = 5e-9,1e5,2000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths=[LAB61/"Cturn_approx_56x56_F.csv",LAB61/"Cnode_approx_58x58_F.csv",
           LAB61/"approx_dab_80us.csv",
           WF/"LAB33_CLOSEDLOOP_4T_20261020/LAB30_L56_100KHZ_20261020.csv",
           WF/"LAB33_CLOSEDLOOP_4T_20261020/LAB30_R56_100KHZ_20261020.csv",
           LAB65/"results.json"]
    ct=np.loadtxt(paths[0],delimiter=",")
    cfull=np.loadtxt(paths[1],delimiter=",")+1e-14*np.eye(58)
    raw=np.loadtxt(paths[2],delimiter=",")
    l,r,_,a=matrices()
    d=np.zeros((58,56))
    for node0,turn0 in ((0,0),(29,28)):
        for k in range(28):
            d[node0+k,turn0+k]=d[node0+k+1,turn0+k]=0.5
    cg=d@np.diag(ct.sum(axis=1))@d.T+1e-14*np.eye(58)
    assert np.linalg.norm(d@ct@d.T+1e-14*np.eye(58)-cfull)<1e-18
    seg=raw[-N-1:-1]
    v=np.fft.rfft(seg[:,1:5],axis=0)[1:41]/N
    obs=np.fft.rfft(seg[:,5:9],axis=0)[1:41]/N
    s=np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1,41)])
    ground_base=np.array([port_y(sh,l,r,cg,a)@vh for sh,vh in zip(s,v)])
    full=np.array([port_y(sh,l,r,cfull,a)@vh for sh,vh in zip(s,v)])
    bb=basis()
    design=np.stack([sh*1e-12*np.stack([bj@vh for bj in bb],axis=-1)
                     for sh,vh in zip(s,v)],axis=0)
    x=design[:20]
    y=(obs-ground_base)[:20]
    xr=np.r_[x.real.reshape(-1,6),x.imag.reshape(-1,6)]
    yr=np.r_[y.real.ravel(),y.imag.ravel()]
    scale=np.linalg.norm(xr,axis=0)
    z=np.linalg.lstsq(xr/scale,yr,rcond=None)[0]/scale
    pred=ground_base+np.einsum("hij,j->hi",design,z)
    m=np.zeros((3,3))
    for zk,(i,j) in zip(z,PAIRS):
        m[i,j]=m[j,i]=zk
    def metric(sl,arr):
        numerator=np.linalg.norm(obs[sl]-arr[sl]); denominator=np.linalg.norm(obs[sl])
        return {"absolute_mA":float(1000*numerator),"relative_pct":float(100*numerator/denominator)}
    prev=json.loads(paths[-1].read_text(encoding="utf-8"))
    result={
        "status":"ORACLE_GROUND_SPATIAL_SHAPE_DIAGNOSTIC_NOT_DEPLOYABLE",
        "input_sha256":{str(p):sha(p) for p in paths},
        "teacher_information_entering_forward_model":"all 56 teacher turn-to-ground row sums; no internal voltages and no interturn teacher C",
        "ground_totals_from_teacher_pF":[float(ct.sum(axis=1)[:28].sum()*1e12),
                                         float(ct.sum(axis=1)[28:].sum()*1e12)],
        "six_C_fitted_pF":z.tolist(),"six_C_energy_eigen_pF":np.linalg.eigvalsh(m).tolist(),
        "six_design_rank":int(np.linalg.matrix_rank(xr/scale)),
        "scores":{"oracle_ground_plus_six":{"h1_20":metric(slice(0,20),pred),
                                              "h11_20":metric(slice(10,20),pred),
                                              "h21_40":metric(slice(20,40),pred)},
                  "full_teacher":{"h1_20":metric(slice(0,20),full),
                                  "h11_20":metric(slice(10,20),full),
                                  "h21_40":metric(slice(20,40),full)}},
        "LAB65_uniform_ground_h11_20_pct":prev["scores"]["h11_20"]["relative_pct"],
    }
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
