"""Virtual offline calibration on LAB61; no new DAB run and no held-out tuning.

Producer sees full teacher C. Estimator consumes exported terminal measurements,
the old R/L template and a normalized COMSOL ground-shape prior only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Small dense systems: avoid BLAS thread-launch overhead in the fixed sweep.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WF = ROOT / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
SRC = WF / "LAB33_CLOSEDLOOP_4T_20261020"
LAB61 = ROOT / "LAB61_APPROX_PROTOTYPE_DAB_20261112"
sys.path.insert(0, str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import PAIRS, T, basis, port_y

DT, F0, N = 5e-9, 1e5, 2000
PORT = [0, 28, 29, 57]
U = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
BP = np.array([1., -1., 0., 0.])
BS = np.array([0., 0., 1., -1.])
CAL_F = np.array([100., 200., 500., 1000.])
MODES = {"pCM": np.array([1., 1., 0., 0.]),
         "sCM": np.array([0., 0., 1., 1.]), "pDM": .5*BP, "sDM": .5*BS}
BANDS = {"h1_10": slice(0, 10), "h11_20": slice(10, 20), "h1_20": slice(0, 20)}
WAVES = {"H0": ROOT / "LAB68B_STEADY_GATE_20261112/H0_160us.csv",
         "H2": ROOT / "LAB67B_FROZEN_CROSS_CONDITION_20261112/H2_bus110_80us.csv",
         "H3": ROOT / "LAB67B_FROZEN_CROSS_CONDITION_20261112/H3_power2_80us.csv"}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def impedance(y, side, short):
    """Floating 1 A differential injection; return side is open or floating-short."""
    b, other = (BP, BS) if side == 0 else (BS, BP)
    if short:
        kkt = np.block([[y, other[:, None]], [other[None, :], np.zeros((1, 1))]])
        rhs = np.r_[b, 0.]
    else:
        kkt, rhs = y, b
    # Pure magnetic networks have two voltage gauges; minimum-norm fixes gauges.
    sol = np.linalg.lstsq(kkt, rhs, rcond=1e-13)[0]
    residual = np.linalg.norm(kkt @ sol-rhs)
    assert residual < 1e-6, residual
    v = sol[:4]
    if short:
        assert abs(other @ v) < 1e-7 * max(1., np.linalg.norm(v))
    return complex(b @ v), complex(other @ v / (b @ v))


def ocsc(y):
    return np.array([impedance(y, side, short)[0] for side in (0, 1) for short in (False, True)])


def setup():
    l, r = (np.loadtxt(SRC / f"LAB30_{name}56_100KHZ_20261020.csv", delimiter=",")
            for name in ("L", "R"))
    a = np.zeros((58, 56))
    d = np.zeros((58, 56))
    for k in range(56):
        j = k if k < 28 else k+1
        a[j, k], a[j+1, k] = -1., 1.
        d[j, k] = d[j+1, k] = .5
    return l, r, a, d


def generate_virtual(l, r, a, d):
    ct = np.loadtxt(LAB61 / "Cturn_approx_56x56_F.csv", delimiter=",")
    cfull = np.loadtxt(LAB61 / "Cnode_approx_58x58_F.csv", delimiter=",") + 1e-14*np.eye(58)
    assert np.linalg.norm(cfull-d@ct@d.T-1e-14*np.eye(58)) < 1e-18
    g = ct.sum(axis=1)
    shape = np.column_stack([np.r_[g[:28]/g[:28].sum(), np.zeros(28)],
                             np.r_[np.zeros(28), g[28:]/g[28:].sum()]])
    # The shape is privileged static geometry information, never called measured.
    np.savetxt(HERE / "ground_shape_prior.csv", shape, delimiter=",")
    freq = np.unique(np.r_[np.geomspace(100., 2e6, 61), CAL_F])
    rows = []
    for f in freq:
        y = port_y(2j*np.pi*f, l, r, cfull, a)
        z = ocsc(y)
        group = U.T @ y @ U
        adm = np.array([group[0, 0], group[1, 1], group.sum()])
        ratio = impedance(y, 0, False)[1]
        values = np.r_[z, adm, ratio]
        rows.append([f, *np.column_stack([values.real, values.imag]).ravel()])
    names = ["Zoc_p", "Zsc_p", "Zoc_s", "Zsc_s", "YA", "YB", "YD", "n_oc"]
    write_csv(HERE / "virtual_offline.csv", ["frequency_Hz", *[f"{x}_{p}" for x in names for p in ("re", "im")]], rows)
    return {"ground_true_totals_audit_only_pF": [float(g[:28].sum()*1e12), float(g[28:].sum()*1e12)],
            "n_producer": len(rows), "source": "same synthetic teacher, not independent hardware"}


def calibrate(l, r, a, d):
    data = np.loadtxt(HERE / "virtual_offline.csv", delimiter=",", skiprows=1)
    zz = data[:, 1::2] + 1j*data[:, 2::2]
    select = np.array([np.flatnonzero(data[:, 0] == f)[0] for f in CAL_F])
    target = zz[select, :4]
    zeros = np.zeros((58, 58))

    def residual(q):
        vals = np.array([ocsc(port_y(2j*np.pi*f, np.exp(q[0])*l, np.exp(q[1])*r, zeros, a)) for f in CAL_F])
        diff = (vals-target)/np.abs(target)
        return np.r_[diff.real.ravel(), diff.imag.ravel()]

    q = np.zeros(2)
    history = []
    for iteration in range(12):
        res = residual(q)
        eps = 1e-5
        jac = np.column_stack([(residual(q+eps*np.eye(2)[k])-residual(q-eps*np.eye(2)[k]))/(2*eps) for k in range(2)])
        step = np.linalg.lstsq(jac, -res, rcond=None)[0]
        history.append({"iteration": iteration, "cost": float(res@res), "scales": np.exp(q).tolist()})
        if np.linalg.norm(step) < 1e-9:
            break
        choices = [q] + [np.clip(q+(2.**(-j))*step, np.log(.5), np.log(2.)) for j in range(10)]
        best = min(choices, key=lambda x: float(residual(x)@residual(x)))
        if np.array_equal(best, q):
            break
        q = best
    cl, cr = np.exp(q[0])*l, np.exp(q[1])*r
    index = int(np.flatnonzero(data[:, 0] == 1000.)[0])
    ca, cb, cd = zz[index, 4:7]/(2j*np.pi*1000.)
    measured = np.array([(ca+cd-cb)/2, (cb+cd-ca)/2, (ca+cb-cd)/2])
    # Each 29-node winding contributes 29*10 fF in the pure equipotential limit.
    totals = measured[:2].real - 29e-14
    assert np.all(totals > 0), totals
    shape = np.loadtxt(HERE / "ground_shape_prior.csv", delimiter=",")
    assert np.max(abs(shape.sum(axis=0)-1)) < 1e-12
    cg = d@np.diag(shape@totals)@d.T + 1e-14*np.eye(58)
    offline_rows = []
    for f, obs in zip(data[:, 0], zz):
        pred = ocsc(port_y(2j*np.pi*f, cl, cr, np.zeros((58, 58)), a))
        offline_rows.append([f, *np.abs(obs[:4]), *np.abs(pred), *[float(100*abs(x-y)/abs(x)) for x, y in zip(obs[:4], pred)]])
    write_csv(HERE / "offline_magnetic_check.csv", ["frequency_Hz", *[f"{method}_{term}" for method in ("reference_ohm", "magnetic_ohm", "error_pct") for term in ("oc_p", "sc_p", "oc_s", "sc_s")]], offline_rows)
    return cl, cr, cg, {"L_scale": float(np.exp(q[0])), "R_scale": float(np.exp(q[1])),
        "training_frequency_Hz": CAL_F.tolist(), "training_relative_residual_norm": float(np.linalg.norm(residual(q))),
        "history": history, "ground_total_pF": (totals*1e12).tolist(),
        "three_conductor_complex_C_pF": [{"re": float(x.real*1e12), "im": float(x.imag*1e12)} for x in measured],
        "n_open_ratio_at_1kHz": {"re": float(zz[index, 7].real), "im": float(zz[index, 7].imag)},
        "equivalent_at_1kHz_not_intrinsic_winding_truth": {
            "Lm_primary_H": float(-1/(2*np.pi*1000*(1/zz[index, 0]).imag)),
            "Rparallel_primary_ohm_including_copper_effects": float(1/(1/zz[index, 0]).real),
            "Ls_secondary_H": float(zz[index, 3].imag/(2*np.pi*1000)),
            "Rs_secondary_ohm": float(zz[index, 3].real)},
        "Rm_status": "not separately identifiable as core loss: template contains winding R, no independent core-loss branch"}


def spectra(raw, cycle):
    seg = raw[(cycle-1)*N:cycle*N]
    assert seg.shape == (N, 9)
    return np.fft.rfft(seg[:, 1:5], axis=0)[1:21]/N, np.fft.rfft(seg[:, 5:9], axis=0)[1:21]/N


def solve_six(x, y, cols):
    xx = x[:, :, cols]
    xr = np.r_[xx.real.reshape(-1, len(cols)), xx.imag.reshape(-1, len(cols))]
    yr = np.r_[y.real.ravel(), y.imag.ravel()]
    scale = np.linalg.norm(xr, axis=0)
    assert np.all(scale > 0)
    solution, _, rank, sv = np.linalg.lstsq(xr/scale, yr, rcond=None)
    z = np.zeros(6)
    z[cols] = solution/scale
    return z, {"rank": int(rank), "singular_values": sv.tolist(), "condition_scaled": float(sv[0]/sv[-1])}


def metric(ref, pred):
    den = float(np.linalg.norm(ref))
    err = float(np.linalg.norm(ref-pred))
    return {"reference_mA": 1000*den, "absolute_mA": 1000*err,
            "relative_pct": 100*err/den if den else None}


def evaluate(l, r, a, cg):
    bb = basis()
    assert np.max(abs(bb@np.ones(4))) < 1e-14
    sh = (1-np.exp(-2j*np.pi*np.arange(1, 21)*F0*DT))/DT
    ybase = np.array([port_y(s, l, r, cg, a) for s in sh])
    waves = {name: np.loadtxt(path, delimiter=",") for name, path in WAVES.items()}
    for name, raw in waves.items():
        assert raw.shape == ((32001 if name == "H0" else 16001), 9)
        assert np.max(abs(np.diff(raw[:, 0])-DT)) < 1e-12
        assert np.isfinite(raw).all()
    v, obs = spectra(waves["H0"], 8)
    x = np.array([s*1e-12*np.stack([b@vv for b in bb], axis=-1) for s, vv in zip(sh, v)])
    base = np.einsum("hij,hj->hi", ybase, v)
    z6, info6 = solve_six(x, obs-base, list(range(6)))
    z3, info3 = solve_six(x, obs-base, [0, 1, 2])
    params = {"six": z6, "symmetric3": z3, "background": np.zeros(6)}
    result = {"six_pF": z6.tolist(), "symmetric3_pF": z3.tolist(), "six_design": info6, "three_design": info3, "conditions": {}}
    m = np.zeros((3, 3))
    for z, (i, j) in zip(z6, PAIRS):
        m[i, j] = m[j, i] = z
    result["M_eigen_pF"] = np.linalg.eigvalsh(m).tolist()
    rows, components = [], []
    boundary = []
    kcl_bound = {}
    for name, raw in waves.items():
        cycles = range(8, 17) if name == "H0" else [8]
        for cycle in cycles:
            vv, ii = spectra(raw, cycle)
            label = f"{name}_cycle{cycle}"
            result["conditions"][label] = {}
            xnew = np.array([s*1e-12*np.stack([b@vh for b in bb], axis=-1) for s, vh in zip(sh, vv)])
            bg = np.einsum("hij,hj->hi", ybase, vv)
            kcl_bound[label] = {}
            for band, sl in BANDS.items():
                minimum = .5*np.linalg.norm((ii-bg)[sl].sum(axis=1))
                kcl_bound[label][band] = {"minimum_error_mA": float(1000*minimum),
                    "minimum_relative_pct": float(100*minimum/np.linalg.norm(ii[sl])),
                    "scope": "any four-terminal zero-row-sum capacitance with this fixed spectral background"}
            start, end = (cycle-1)*N, cycle*N
            dv = (raw[start:end, 1:5]-raw[start-1:end-1, 1:5])/DT
            exact_derivative = np.fft.rfft(dv, axis=0)[1:21]/N
            correction = (raw[end-1, 1:5]-raw[start-1, 1:5])/(DT*N)
            assert np.max(abs(exact_derivative-sh[:, None]*vv-correction)) < 1e-4
            kc = np.einsum("j,jab->ab", z6*1e-12, bb)
            term = correction@kc.T
            capref = np.einsum("hij,j->hi", xnew, z6)
            boundary.append({"window": label,
                "derivative_boundary_cap_mA": float(1e3*np.sqrt(20)*np.linalg.norm(term)),
                "periodic_cap_norm_mA": float(1e3*np.linalg.norm(capref)),
                "boundary_vs_cap_pct": float(100*np.sqrt(20)*np.linalg.norm(term)/np.linalg.norm(capref))})
            for model, z in params.items():
                pred = bg+np.einsum("hij,j->hi", xnew, z)
                assert np.max(abs(pred.sum(axis=1)-bg.sum(axis=1))) < 1e-10
                measurements = {"four": (ii, pred), **{m: (ii@vct, pred@vct) for m, vct in MODES.items()},
                                **{f"terminal{j+1}": (ii[:, j], pred[:, j]) for j in range(4)}}
                score = {channel: {band: metric(rr[sl], pp[sl]) for band, sl in BANDS.items()} for channel, (rr, pp) in measurements.items()}
                result["conditions"][label][model] = score
                for h in range(20):
                    rows.append([label, model, h+1, (h+1)*F0, 1e3*np.linalg.norm(ii[h]), 1e3*np.linalg.norm(ii[h]-pred[h])])
                    for channel in range(4):
                        components.append([label, model, h+1, channel+1, ii[h, channel].real, ii[h, channel].imag, pred[h, channel].real, pred[h, channel].imag,
                            abs(ii[h, channel]-pred[h, channel])*1e3, abs(abs(ii[h, channel])-abs(pred[h, channel]))*1e3,
                            float(np.angle(pred[h, channel]*np.conj(ii[h, channel]), deg=True))])
    write_csv(HERE / "per_harmonic.csv", ["window", "model", "harmonic", "frequency_Hz", "reference_four_mA", "error_four_mA"], rows)
    write_csv(HERE / "per_terminal_complex.csv", ["window", "model", "harmonic", "terminal", "Iref_re_A", "Iref_im_A", "Ipred_re_A", "Ipred_im_A", "complex_error_mA", "magnitude_error_mA", "phase_error_deg"], components)
    result["finite_window_derivative_audit"] = boundary
    result["KCL_error_lower_bound"] = kcl_bound
    result["periodic_state_warning"] = "s_h Y prediction assumes periodic hidden states; derivative correction is audited, not silently applied to background states"
    result["five_percent_gate"] = all(result["conditions"][x]["six"]["four"]["h11_20"]["relative_pct"] <= 5 for x in result["conditions"])
    return result


def offline_frozen_check(l, r, a, cg, z):
    data = np.loadtxt(HERE / "virtual_offline.csv", delimiter=",", skiprows=1)
    reference = data[:, 1::2]+1j*data[:, 2::2]
    kc = np.einsum("j,jab->ab", np.array(z)*1e-12, basis())
    rows = []
    for f, ref in zip(data[:, 0], reference):
        s = 2j*np.pi*f
        pred = ocsc(port_y(s, l, r, cg, a)+s*kc)
        for j, term in enumerate(("oc_p", "sc_p", "oc_s", "sc_s")):
            rows.append([f, term, ref[j].real, ref[j].imag, pred[j].real, pred[j].imag,
                         100*abs(ref[j]-pred[j])/abs(ref[j])])
    write_csv(HERE / "offline_frozen_prediction.csv", ["frequency_Hz", "termination", "Zref_re_ohm", "Zref_im_ohm", "Zpred_re_ohm", "Zpred_im_ohm", "complex_error_pct"], rows)


def self_checks():
    # A passive three-conductor network must recover its independent branches.
    cp, cs, cx = 351e-12, 22e-12, 81e-12
    aa, bb, dd = cp+cx, cs+cx, cp+cs
    assert np.allclose([(aa+dd-bb)/2, (bb+dd-aa)/2, (aa+bb-dd)/2], [cp, cs, cx], rtol=1e-12, atol=0)
    y = np.array([[2., -2., 0., 0.], [-2., 2., 0., 0.], [0., 0., 3., -3.], [0., 0., -3., 3.]])
    assert abs(impedance(y, 0, False)[0]-.5) < 1e-12
    assert abs(impedance(y, 1, True)[0]-1/3) < 1e-12


def main():
    start = time.monotonic()
    self_checks()
    print("LAB69B START: virtual offline calibration, fixed H0 fit, frozen held-out spectra", flush=True)
    l, r, a, d = setup()
    producer = generate_virtual(l, r, a, d)
    print("Virtual instrument sweep complete", flush=True)
    cl, cr, cg, calibration = calibrate(l, r, a, d)
    print("Offline anchors fixed:", json.dumps(calibration, ensure_ascii=False), flush=True)
    estimates = evaluate(cl, cr, a, cg)
    offline_frozen_check(cl, cr, a, cg, estimates["six_pF"])
    inputs = [HERE / "PROTOCOL.md", HERE / "run.py", LAB61 / "Cturn_approx_56x56_F.csv", LAB61 / "Cnode_approx_58x58_F.csv",
              SRC / "LAB30_L56_100KHZ_20261020.csv", SRC / "LAB30_R56_100KHZ_20261020.csv", *WAVES.values()]
    result = {"status": "VIRTUAL_ANCHOR_TEST_COMPLETE_NOT_HARDWARE_CALIBRATION", "producer_audit": producer,
              "offline_calibration": calibration, "fit_and_prediction": estimates,
              "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
              "runtime_s": time.monotonic()-start, "self_checks": "pass",
              "limitations": ["ground shape prior from same synthetic teacher", "no measured core loss or frequency-dependent magnetic truth", "periodic-state harmonic prediction is not continuous causal replay", "no hardware uncertainty or measurement noise added"]}
    save_json(HERE / "results.json", result)
    print("LAB69B COMPLETE", json.dumps({"runtime_s": result["runtime_s"], "gate": estimates["five_percent_gate"],
        "six_pF": estimates["six_pF"], "M_eigen_pF": estimates["M_eigen_pF"],
        "scores_h11_20": {x: estimates["conditions"][x]["six"]["four"]["h11_20"]["relative_pct"] for x in ("H0_cycle8", "H2_cycle8", "H3_cycle8")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (HERE / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
