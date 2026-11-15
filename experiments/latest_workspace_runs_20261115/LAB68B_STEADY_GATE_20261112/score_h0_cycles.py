"""Diagnostic only: frozen LAB65B H0 predictor across later H0 PWM cycles."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\高频变压器")
WF = ROOT / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
sys.path.insert(0, str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import basis, port_y  # noqa: E402


def main() -> None:
    raw = np.loadtxt(HERE / "H0_160us.csv", delimiter=",")
    assert raw.shape == (32001, 9)
    source = WF / "LAB33_CLOSEDLOOP_4T_20261020"
    l, r = (np.loadtxt(source / f"LAB30_{x}56_100KHZ_20261020.csv", delimiter=",")
            for x in ("L", "R"))
    a = np.zeros((58, 56))
    for k in range(56):
        j = k if k < 28 else k+1
        a[j, k], a[j+1, k] = -1, 1
    params = json.loads((ROOT / "LAB65B_UNIFORM_GROUND_SIX_PORT_20261112/results.json").read_text(encoding="utf-8"))
    cp, cs = np.array(params["ground_total_pF"])*1e-12
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0+k, turn0+k] = d[node0+k+1, turn0+k] = .5
    cg = d @ np.diag(np.r_[np.full(28, cp/28), np.full(28, cs/28)]) @ d.T
    cg += 1e-14*np.eye(58)
    kc = np.einsum("j,jab->ab", np.array(params["six_C_pF"])*1e-12, basis())
    sh = np.array([(1-np.exp(-2j*np.pi*h*1e5*5e-9))/5e-9 for h in range(1, 41)])
    y = np.array([port_y(s, l, r, cg, a)+s*kc for s in sh])
    result = {"status": "DIAGNOSTIC_NOT_STEADY_STATE_ACCEPTANCE", "cycles": {}}
    for cycle in (8, 13, 14, 15, 16):
        seg = raw[(cycle-1)*2000:cycle*2000]
        v = np.fft.rfft(seg[:, 1:5], axis=0)[1:41]/2000
        obs = np.fft.rfft(seg[:, 5:9], axis=0)[1:41]/2000
        pred = np.einsum("hij,hj->hi", y, v)
        sl = slice(10, 20)
        cm = np.array([0., 0., 1., 1.])
        result["cycles"][str(cycle)] = {
            "h11_20_four_relative_pct": float(100*np.linalg.norm(obs[sl]-pred[sl])/np.linalg.norm(obs[sl])),
            "h11_20_four_absolute_mA": float(1e3*np.linalg.norm(obs[sl]-pred[sl])),
            "h11_20_secondary_cm_relative_pct": float(100*np.linalg.norm((obs[sl]-pred[sl])@cm)/np.linalg.norm(obs[sl]@cm)),
        }
    (HERE / "frozen_h0_cycles.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
