"""Locked h1-20 conditional six-coordinate fit and cross-modulation prediction."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF1 = HERE.parent
sys.path.insert(0, str(WF1 / "LAB33_CLOSEDLOOP_4T_20261020"))
sys.path.insert(0, str(WF1 / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from analysis_support import matrices  # noqa: E402
from run import basis, matrix_from_z, modal_h, port_y  # noqa: E402

N = 2000
F0 = 100000.0
BASES = basis()


def load_record(mode):
    path = HERE / f"{mode}_80us.csv"
    x = np.loadtxt(path, delimiter=",")
    assert x.shape == (16001, 9) and np.isfinite(x).all()
    t = x[:, 0]
    dt = float(np.median(np.diff(t)))
    assert abs(dt - 5e-9) < 1e-12 and np.max(abs(np.diff(t) - dt)) < 1e-12
    last, prev = x[-N-1:-1], x[-2*N-1:-N-1]
    drift = np.linalg.norm(last[:, 1:] - prev[:, 1:], axis=0) / np.linalg.norm(last[:, 1:], axis=0)
    power = float(np.mean(last[:, 1] * last[:, 5] + last[:, 2] * last[:, 6]))
    secondary_power = float(np.mean(last[:, 3] * last[:, 7] + last[:, 4] * last[:, 8]))
    v = np.fft.rfft(last[:, 1:5], axis=0) / N
    i = np.fft.rfft(last[:, 5:9], axis=0) / N
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dt": dt,
            "drift": float(max(drift)), "power_W": power,
            "secondary_power_W": secondary_power,
            "terminal_power_balance_W": power + secondary_power,
            "i_rms_A": float(np.sqrt(np.mean((last[:, 5] - last[:, 6])**2))),
            "v": v, "i": i[1:41]}


def gate_check(mode, bridge):
    x = np.loadtxt(HERE / f"{mode}_gates_{bridge}.csv", delimiter=",")
    assert x.shape[1] == 5 and np.isfinite(x).all()
    x = x[(x[:, 0] >= 70e-6) & (x[:, 0] < 80e-6)]
    g = x[:, 1:] > 10
    on = g[:, [0, 2]] & g[:, [1, 3]]
    off = ~g[:, [0, 2]] & ~g[:, [1, 3]]
    off_intervals = []
    for leg in range(2):
        edges = np.flatnonzero(np.diff(np.r_[False, off[:, leg], False].astype(int)))
        off_intervals.append((x[edges[1::2]-1, 0] - x[edges[::2], 0]).tolist())
    return {"both_on_samples": int(on.sum()),
            "both_off_fraction_by_leg": np.mean(off, axis=0).tolist(),
            "both_off_interval_s_by_leg": off_intervals,
            "gate_levels_V": np.unique(x[:, 1:]).tolist()}


def forward(v, dt, l, r, c, a, gport):
    mag, ground, design = [], [], []
    for h in range(1, 41):
        sh = (1 - np.exp(-2j*np.pi*h*F0*dt)) / dt
        vh = v[h]
        mag.append(port_y(sh,l,r,np.zeros_like(c),a) @ vh)
        ground.append(sh*gport @ vh)
        design.append(np.stack([sh*1e-12*b @ vh for b in BASES], axis=-1))
    return np.asarray(mag)+np.asarray(ground), np.asarray(design)


def score(obs, pred):
    weights = {"primary_CM": [1,1,0,0], "secondary_CM": [0,0,1,1],
               "primary_DM": [.5,-.5,0,0], "secondary_DM": [0,0,.5,-.5]}
    out = {}
    for label, w in weights.items():
        o, p = obs[:20] @ np.asarray(w), pred[:20] @ np.asarray(w)
        out[label] = {"absolute_error_A": float(np.linalg.norm(o-p)),
                      "relative_error": float(np.linalg.norm(o-p)/np.linalg.norm(o)),
                      "observed_norm_A": float(np.linalg.norm(o))}
    return out


def main():
    rec = {name: load_record(name) for name in ("sps","tps")}
    gates = {name: {b: gate_check(name,b) for b in ("p","s")} for name in rec}
    p1, p2 = rec["sps"]["power_W"], rec["tps"]["power_W"]
    mismatch = abs(p1-p2)/abs(p1)
    gate_pass = all(q["both_on_samples"] == 0 and
                    all(.005 < f < .05 for f in q["both_off_fraction_by_leg"])
                    for item in gates.values() for q in item.values())
    numerical_gate_pass = bool(gate_pass and mismatch <= .05 and
                          all(r["drift"] <= .05 for r in rec.values()))
    result = {"gate_pass": gate_pass, "power_mismatch_fraction": mismatch,
              "numerical_gate_pass": numerical_gate_pass,
              "device_stress_and_ZVS_verified": False,
              "gates": gates,
              "operating": {name: {k: val for k,val in r.items() if k not in ("v","i")}
                            for name,r in rec.items()},
              "fixed_frequency_band_Hz": [100000,2000000],
              "warning": "One numerical run per point; not hardware, not an optimized TPS schedule."}
    if numerical_gate_pass:
        l,r,c_raw,a = matrices(); c = c_raw + 1e-14*np.eye(58)
        gnode = np.diag(c.sum(axis=1)); h = modal_h(l,a)
        gport = h.T @ gnode @ h
        for name in rec:
            rec[name]["base"], rec[name]["design"] = forward(rec[name]["v"],rec[name]["dt"],l,r,c,a,gport)
        fits = {}
        for train,test in (("sps","tps"),("tps","sps")):
            source = rec[train]; target = rec[test]
            j = source["design"][:20]
            x = np.r_[j.real.reshape(-1,6), j.imag.reshape(-1,6)]
            sv = np.linalg.svd(x,compute_uv=False)
            scale = np.linalg.norm(x,axis=0)
            sv_norm = np.linalg.svd(x/scale,compute_uv=False)
            y = source["i"][:20] - source["base"][:20]
            yr = np.r_[y.real.ravel(),y.imag.ravel()]
            z = np.linalg.lstsq(x/scale,yr,rcond=None)[0]/scale
            own = source["base"] + np.einsum("hij,j->hi",source["design"],z)
            frozen = target["base"] + np.einsum("hij,j->hi",target["design"],z)
            fits[train] = {"heldout_modulation": test,"z_pF": z.tolist(),
                           "rank": int(np.linalg.matrix_rank(x)),
                           "energy_eigenvalues_pF": np.linalg.eigvalsh(matrix_from_z(z*1e-12)/1e-12).tolist(),
                           "singular_values_A_per_pF": sv.tolist(),
                           "column_normalized_singular_values": sv_norm.tolist(),
                           "fit_h1_20": score(source["i"],own),
                           "frozen_h1_20": score(target["i"],frozen)}
        result["fits"] = fits
        result["sigma6_TPS_over_SPS"] = (fits["tps"]["singular_values_A_per_pF"][-1]
                                          / fits["sps"]["singular_values_A_per_pF"][-1])
    (HERE / "results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
