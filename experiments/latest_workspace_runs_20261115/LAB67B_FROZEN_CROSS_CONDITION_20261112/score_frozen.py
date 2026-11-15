"""Frozen LAB65B predictor on new IW+OW H0/H2/H3; no parameter fit here."""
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
LAB65 = ROOT / "LAB65B_UNIFORM_GROUND_SIX_PORT_20261112"
sys.path.insert(0, str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import basis, port_y  # noqa: E402

DT, F0, N = 5e-9, 1e5, 2000
FILES = {
    "H0_train": ROOT / "LAB61_APPROX_PROTOTYPE_DAB_20261112/approx_dab_80us.csv",
    "H2_bus110": HERE / "H2_bus110_80us.csv",
    "H3_power2": HERE / "H3_power2_80us.csv",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spectra(path: Path):
    raw = np.loadtxt(path, delimiter=",")
    assert raw.shape == (16001, 9)
    assert abs(raw[-1, 0] - 8e-5) < 1e-12
    assert np.max(abs(np.diff(raw[:, 0]) - DT)) < 1e-12
    seg = raw[-N-1:-1]
    return (np.fft.rfft(seg[:, 1:5], axis=0)[1:41] / N,
            np.fft.rfft(seg[:, 5:9], axis=0)[1:41] / N,
            raw)


def score(ref, pred, sl):
    rr, ee = ref[sl], ref[sl] - pred[sl]
    return {"reference_mA": float(1e3 * np.linalg.norm(rr)),
            "absolute_mA": float(1e3 * np.linalg.norm(ee)),
            "relative_pct": float(100 * np.linalg.norm(ee) / np.linalg.norm(rr))}


def main():
    source = WF / "LAB33_CLOSEDLOOP_4T_20261020"
    lpath, rpath = (source / f"LAB30_{x}56_100KHZ_20261020.csv" for x in ("L", "R"))
    l, r = (np.loadtxt(p, delimiter=",") for p in (lpath, rpath))
    assert l.shape == r.shape == (56, 56)
    a = np.zeros((58, 56))
    for k in range(56):
        j = k if k < 28 else k + 1
        a[j, k] = -1
        a[j+1, k] = 1
    params_path = LAB65 / "results.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    cp, cs = np.array(params["ground_total_pF"]) * 1e-12
    z = np.array(params["six_C_pF"])
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0+k, turn0+k] = d[node0+k+1, turn0+k] = .5
    cg = d @ np.diag(np.r_[np.full(28, cp/28), np.full(28, cs/28)]) @ d.T
    cg += 1e-14 * np.eye(58)
    bb = basis()
    s = np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1, 41)])
    ybase = np.array([port_y(sh, l, r, cg, a) for sh in s])
    kc = np.einsum("j,jab->ab", z*1e-12, bb)
    modes = {
        "pCM": np.array([1, 1, 0, 0]),
        "sCM": np.array([0, 0, 1, 1]),
        "pDM": np.array([.5, -.5, 0, 0]),
        "sDM": np.array([0, 0, .5, -.5]),
    }
    result = {"protocol": "LAB65B H0 coefficients frozen; same new IW+OW teacher; H2/H3 never fitted",
              "parameter_source": str(params_path),
              "input_sha256": {str(p): digest(p) for p in [lpath, rpath, params_path, *FILES.values()]},
              "frozen_ground_total_pF": params["ground_total_pF"],
              "frozen_six_C_pF": params["six_C_pF"], "conditions": {}}
    rows = []
    for name, path in FILES.items():
        v, obs, raw = spectra(path)
        pred = np.einsum("hij,hj->hi", ybase+s[:, None, None]*kc[None, :, :], v)
        bands = {"h1_10": slice(0, 10), "h11_20": slice(10, 20),
                 "h1_20": slice(0, 20), "h21_40": slice(20, 40)}
        condition = {"four": {k: score(obs, pred, sl) for k, sl in bands.items()},
                     "modes": {m: {k: score(obs @ vec, pred @ vec, sl)
                                   for k, sl in bands.items()} for m, vec in modes.items()}}
        seg = raw[-N-1:-1]
        vp, vs = seg[:, 1]-seg[:, 2], seg[:, 3]-seg[:, 4]
        ip, iss = .5*(seg[:, 5]-seg[:, 6]), .5*(seg[:, 7]-seg[:, 8])
        condition["mean_diff_power_W"] = {"primary": float(np.mean(vp*ip)),
                                           "secondary": float(np.mean(vs*iss))}
        result["conditions"][name] = condition
        for h in range(40):
            rows.append([name, h+1, (h+1)*F0, float(1e3*np.linalg.norm(obs[h])),
                         float(1e3*np.linalg.norm(obs[h]-pred[h]))])
    with (HERE / "per_harmonic.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["condition", "harmonic", "frequency_Hz", "reference_four_norm_mA", "error_four_mA"])
        writer.writerows(rows)
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: value["four"] for name, value in result["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
