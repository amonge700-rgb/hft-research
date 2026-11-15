"""EXP-032: direct low-dimensional identification from one natural DAB window.

The periodic edge waveform is represented by all odd harmonics through 10 MHz.
For an LTI network, fitting these synchronized Fourier coefficients is exactly
the periodic steady-state form of fitting the sampled time record.  Unlike
EXP-025, single_direct never reconstructs an unconstrained 2x2 Y matrix.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E24 = ROOT.parent / "experiment24_fisher_identifiable_graph_modes_20260917"
sys.path.insert(0, str(E24))
from run_exp24 import load_teachers, solve_port_np

OUT = ROOT / "results"
FS = 20_000.0
H = np.arange(1, 502, 2)                 # every odd DAB harmonic to 10.02 MHz
FREQ = FS * H
WINDOWS = [(1.00, 20.0), (.86, 8.0), (.96, 17.0), (1.05, 29.0), (1.14, 41.0)]
TR_LIST = np.array([20e-9, 50e-9, 100e-9, 200e-9, 500e-9])
BOUNDS = np.array([.18, .10, .10])
SNR_DB = 45.0
NS = 8192


def rebuild_physical(t, z):
    """EXP-027 final 3-D physical coordinates, copied without torch dependency."""
    z = np.asarray(z, float); c0 = t["C"]
    mutual = -c0.copy(); np.fill_diagonal(mutual, 0); cref = c0.sum(1)
    for i in range(8):
        for j in range(i+1, 8):
            same = (i < 4) == (j < 4)
            scale = math.exp(float(z[0])) if not same else 1.0
            mutual[i, j] = mutual[j, i] = mutual[i, j]*scale
    c = -mutual; np.fill_diagonal(c, cref+mutual.sum(1))
    l0 = (t["L"]+t["L"].T)/2
    w, q = np.linalg.eigh(l0); ids = np.argsort(w)[-2:]; w = np.maximum(w, 1e-12)
    for k, idx in enumerate(ids): w[idx] *= math.exp(float(z[1+k]))
    l = (q*w)@q.T
    return c, (l+l.T)/2


def bridge_phasors(ratio, phase_deg, tr, vdc=400.0, dead=100e-9):
    amp = 4*vdc/(np.pi*H) * np.sinc(FREQ*tr) * np.cos(np.pi*FREQ*dead)
    v1 = amp.astype(complex)
    v2 = ratio*amp*np.exp(-1j*H*np.deg2rad(phase_deg))
    return np.stack([v1, v2], axis=1)


def current_response(t, z, tr, windows):
    y = solve_port_np(*rebuild_physical(t, z), FREQ)
    vs, currents = [], []
    for ratio, phi in windows:
        v = bridge_phasors(ratio, phi, tr)
        vs.append(v)
        currents.append(np.einsum("kij,kj->ki", y, v))
    return np.stack(vs), np.stack(currents), y


def add_fft_noise(x, rng, snr_db=SNR_DB):
    """Noise of synchronized FFT coefficients from an NS-sample time record."""
    time_rms = np.sqrt(np.sum(np.abs(x)**2, axis=(0, 1))/2.0)
    sigma_time = time_rms * 10**(-snr_db/20)
    sigma_fft = sigma_time*np.sqrt(2.0/NS)
    noise = (rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))/np.sqrt(2.0)
    return x + noise*sigma_fft[None, None, :]


def direct_scale(i0):
    """Per-channel FFT noise sigma for maximum-likelihood whitening."""
    time_rms = np.sqrt(np.sum(np.abs(i0)**2, axis=(0, 1))/2.0)
    sigma_time = time_rms * 10**(-SNR_DB/20)
    sigma_fft = sigma_time*np.sqrt(2.0/NS)
    return sigma_fft[None, None, :]+1e-18


def direct_feature(t, z, tr, windows):
    _, i, _ = current_response(t, z, tr, windows)
    _, i0, _ = current_response(t, np.zeros(3), tr, windows)
    q = (i-i0)/direct_scale(i0)
    return np.r_[q.real.ravel(), q.imag.ravel()]


def direct_measured_feature(t, z, tr, windows, rng):
    _, i, _ = current_response(t, z, tr, windows)
    _, i0, _ = current_response(t, np.zeros(3), tr, windows)
    inoise = add_fft_noise(i, rng)
    q = (inoise-i0)/direct_scale(i0)
    return np.r_[q.real.ravel(), q.imag.ravel()]


def y_scale(y0):
    floor = .02*np.linalg.norm(y0, axis=(1, 2), keepdims=True)
    return np.maximum(np.abs(y0), floor+1e-15)


def y_feature(t, z, mask=None):
    y = solve_port_np(*rebuild_physical(t, z), FREQ)
    y0 = solve_port_np(t["C"], t["L"], FREQ)
    q = (y-y0)/y_scale(y0)
    if mask is not None: q = q[mask]
    return np.r_[q.real.ravel(), q.imag.ravel()]


def y_excitation_mask(tr, windows, relative_floor=1e-4):
    smin = []
    for k in range(len(FREQ)):
        v = np.stack([bridge_phasors(r, p, tr)[k] for r, p in windows], axis=1)
        s = np.linalg.svd(v, compute_uv=False)
        smin.append(s[-1] if len(s) > 1 else 0.0)
    smin = np.asarray(smin)
    return smin > relative_floor*np.max(smin)


def reconstruct_y(t, z, tr, windows, rng):
    vs, currents, ytrue = current_response(t, z, tr, windows)
    inoise = add_fft_noise(currents, rng)
    yh, cond = [], []
    for k in range(len(FREQ)):
        v = vs[:, k, :].T
        i = inoise[:, k, :].T
        gram = v@v.conj().T
        cond.append(np.linalg.cond(gram))
        yh.append(i@np.linalg.pinv(v))
    return np.stack(yh), ytrue, np.asarray(cond)


def jacobian(fun, h=5e-4):
    j = []
    for k in range(3):
        zp = np.zeros(3); zm = np.zeros(3); zp[k] = h; zm[k] = -h
        j.append((fun(zp)-fun(zm))/(2*h))
    return np.stack(j, axis=1)


def estimate_linear(j, feature, lam=1.0):
    z = np.linalg.solve(j.T@j+lam*np.eye(3), j.T@feature)
    return np.clip(z, -2*BOUNDS, 2*BOUNDS)


def estimate_gated(j, feature, rank=2, lam=3e-4):
    """Diagnostic Fisher gate: update only the strongest observable subspace."""
    _, _, vh = np.linalg.svd(j, full_matrices=False); b = vh.T[:, :rank]; a = j@b
    z = b@np.linalg.solve(a.T@a+lam*np.eye(rank), a.T@feature)
    return np.clip(z, -2*BOUNDS, 2*BOUNDS)


def jdiag(j):
    s = np.linalg.svd(j, compute_uv=False)
    norms = np.linalg.norm(j, axis=0)
    corr = np.corrcoef(j.T)
    return dict(s1=float(s[0]), s2=float(s[1]), s3=float(s[2]),
                condition=float(s[0]/max(s[-1], 1e-30)),
                numerical_rank=int(np.linalg.matrix_rank(j, tol=s[0]*1e-8)),
                norm_c=float(norms[0]), norm_m1=float(norms[1]), norm_m2=float(norms[2]),
                max_abs_correlation=float(np.max(np.abs(corr-np.eye(3)))))


def legacy_pulse_audit():
    fs = 100e6; n = 2**19; t = np.arange(n)/fs
    t0 = .35e-3; width = 1e-3; tr = 50e-9
    v = .5*(np.tanh((t-t0)/tr)-np.tanh((t-t0-width)/tr)); v -= v.mean()
    vf = np.abs(np.fft.rfft(v)); f = np.fft.rfftfreq(n, 1/fs); vf /= vf.max()
    rows = []
    for target in (8.5e3, 1.04e6, 6.1e6):
        idx = int(np.argmin(np.abs(f-target)))
        rows.append(dict(target_hz=target, nearest_bin_hz=float(f[idx]), relative_amplitude=float(vf[idx])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick: a.cases, a.seeds = 2, 1
    teachers = load_teachers(); rows = []; diags = []; tic = time.time()
    for gid in (10, 11):
        t = teachers[gid]
        for tr in TR_LIST:
            single = [WINDOWS[0]]; multi = WINDOWS[1:]
            ymask = y_excitation_mask(tr, multi)
            jy = jacobian(lambda z: y_feature(t, z, ymask))
            jys = jacobian(lambda z: y_feature(t, z))
            js = jacobian(lambda z: direct_feature(t, z, tr, single))
            jm = jacobian(lambda z: direct_feature(t, z, tr, multi))
            for method, j in (("single_direct", js), ("multi_direct", jm), ("multi_y", jy), ("single_y", jys)):
                diags.append(dict(graph=gid, rise_time_ns=tr*1e9, method=method, **jdiag(j)))
            for seed in range(a.seeds):
                rng = np.random.default_rng(320000+gid*1000+int(tr*1e9)*10+seed)
                for case in range(a.cases):
                    z = rng.uniform(-BOUNDS, BOUNDS)
                    fs = direct_measured_feature(t, z, tr, single, rng)
                    fm = direct_measured_feature(t, z, tr, multi, rng)
                    yhm, ytrue, cm = reconstruct_y(t, z, tr, multi, rng)
                    yhs, _, cs = reconstruct_y(t, z, tr, single, rng)
                    y0 = solve_port_np(t["C"], t["L"], FREQ)
                    qym = ((yhm-y0)/y_scale(y0))[ymask]
                    fym = np.r_[qym.real.ravel(), qym.imag.ravel()]
                    fys = np.r_[((yhs-y0)/y_scale(y0)).real.ravel(), ((yhs-y0)/y_scale(y0)).imag.ravel()]
                    estimates = {
                        "nominal": np.zeros(3),
                        "single_direct": estimate_linear(js, fs),
                        "single_gated2": estimate_gated(js, fs),
                        "multi_direct": estimate_linear(jm, fm),
                        "multi_gated2": estimate_gated(jm, fm),
                        "multi_y": estimate_linear(jy, fym),
                        "single_y": estimate_linear(jys, fys),
                    }
                    for method, zh in estimates.items():
                        yp = solve_port_np(*rebuild_physical(t, zh), FREQ)
                        rows.append(dict(graph=gid, rise_time_ns=tr*1e9, seed=seed, case=case, method=method,
                            parameter_rmse=float(np.sqrt(np.mean((zh-z)**2))),
                            c_mae=float(abs(zh[0]-z[0])), m_mae=float(np.mean(np.abs(zh[1:]-z[1:]))),
                            response_error=float(np.linalg.norm(yp-ytrue)/np.linalg.norm(ytrue)),
                            y_error=float(np.linalg.norm((yhm if method=="multi_y" else yhs)-ytrue)/np.linalg.norm(ytrue)) if method in ("multi_y","single_y") else np.nan,
                            excitation_condition=float(np.median(cm if method=="multi_y" else cs)) if method in ("multi_y","single_y") else np.nan))
    df = pd.DataFrame(rows); dg = pd.DataFrame(diags); OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT/"monte_carlo.csv", index=False); dg.to_csv(OUT/"fisher_diagnostics.csv", index=False)
    pulse = legacy_pulse_audit(); pd.DataFrame(pulse).to_csv(OUT/"legacy_pulse_spectrum.csv", index=False)
    agg = df.groupby(["rise_time_ns","method"])[["parameter_rmse","c_mae","m_mae","response_error","y_error","excitation_condition"]].mean().reset_index()
    agg.to_csv(OUT/"method_summary.csv", index=False)
    base = agg[agg.method=="nominal"].set_index("rise_time_ns")["parameter_rmse"]
    sd = agg[agg.method=="single_direct"].set_index("rise_time_ns")
    md = agg[agg.method=="multi_direct"].set_index("rise_time_ns")
    acceptance = {}
    for tr in TR_LIST*1e9:
        dgr = dg[(dg.method=="single_direct") & (dg.rise_time_ns==tr)]
        acceptance[str(int(tr))] = {
            "rank3_all_geometries": bool((dgr.numerical_rank==3).all()),
            "rmse_improvement_vs_nominal": float(1-sd.loc[tr,"parameter_rmse"]/base.loc[tr]),
            "c_mae": float(sd.loc[tr,"c_mae"]),
            "single_to_multi_rmse_ratio": float(sd.loc[tr,"parameter_rmse"]/md.loc[tr,"parameter_rmse"]),
        }
        x = acceptance[str(int(tr))]
        x["pass"] = bool(x["rank3_all_geometries"] and x["rmse_improvement_vs_nominal"]>=.30 and x["c_mae"]<=.063 and x["single_to_multi_rmse_ratio"]<=2.0)
    summary = {"experiment":"EXP-032", "scope":"simulation-only direct 3-parameter estimation from one natural SPS-DAB operating window",
        "cases_per_seed_geometry":a.cases,"seeds":a.seeds,"test_geometries":[10,11],"snr_db":SNR_DB,
        "harmonics":len(H),"frequency_max_hz":float(FREQ[-1]),"runtime_seconds":time.time()-tic,
        "acceptance":acceptance,"legacy_pulse_spectrum":pulse,
        "metrics":agg.to_dict(orient="records")}
    (OUT/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"acceptance":acceptance,"runtime_seconds":summary["runtime_seconds"]},ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
