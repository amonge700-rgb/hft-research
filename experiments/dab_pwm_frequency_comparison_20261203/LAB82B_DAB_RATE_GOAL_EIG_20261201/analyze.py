"""Normal-PWM frequency and selector comparison; never overwrites archival data."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import PAIRS, basis, modal_h, port_y  # noqa: E402

SAMPLE = 5e-9
NOISE = 0.1e-3
GOAL_SCALE = 0.5e-3
PRIOR = 100.0  # pF, selector only
TRIALS = 64
HISTORICAL = (WF / "LAB38_FOUR_CURRENT_DAB_20261026/closedloop_80us_5ns_four_current.csv",
              WF / "LAB42_CM_PAPER_PLAN_AUDIT_20261028/closedloop_80us_5ns_four_current_bus110.csv")
CHANNELS = ("P+", "P-", "S+", "S-")


def record(path, fs, harmonics, n=None, *, end_shift=0):
    x = np.loadtxt(path, delimiter=",")
    dt = np.diff(x[:, 0])
    assert x.shape[1] == 9 and np.isfinite(x).all() and np.allclose(dt, SAMPLE, rtol=0, atol=1e-12), path
    if end_shift:
        x = x[:-end_shift]
    period = round(1 / fs / SAMPLE)
    n = n or round(50e-6 / SAMPLE)
    assert len(x) >= n + 1 and n % period == 0, path
    window = x[-n-1:-1, 1:]
    steps = np.fft.rfft(window, axis=0) / n
    # Independent of nominal indexing: check the largest primary DM line in (0, 300 kHz].
    freqs = np.fft.rfftfreq(n, SAMPLE)
    low = (freqs > 0) & (freqs <= 300001)
    nominal_rate_check = freqs[low][np.argmax(np.abs(steps[low, 0] - steps[low, 1]))]
    assert abs(nominal_rate_check - fs) < 1, (path, "observed primary DM fundamental", nominal_rate_check)
    steps = steps[harmonics * (n // period)]
    out = dict(v=steps[:, :4], i=steps[:, 4:])
    if len(x) >= 2 * period + 1:
        cur, prev = x[-period-1:-1, 1:], x[-2*period-1:-period-1, 1:]
        out["cycle_delta_pct"] = [100 * float(np.linalg.norm(a-b) / np.linalg.norm(a))
                                  for a, b in zip((cur[:, :4], cur[:, 4:]), (prev[:, :4], prev[:, 4:]))]
    out["source"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         samples=int(len(x)), start_s=float(x[-n-1, 0]), end_exclusive_s=float(x[-1, 0]),
                         primary_DM_largest_line_under_300k_Hz=float(nominal_rate_check),
                         port_rms_A=np.sqrt(np.mean(window[:, 4:]**2, axis=0)).tolist(),
                         port_max_abs_V=np.max(np.abs(window[:, :4]), axis=0).tolist(),
                         winding_DM_power_W=np.mean(
                             (window[:, [0, 2]]-window[:, [1, 3]])
                             * (window[:, [4, 6]]-window[:, [5, 7]])/2, axis=0).tolist())
    return out


def attach(rec, frequencies, l, r, c, a, gport, b):
    s = (1 - np.exp(-2j * np.pi * frequencies * SAMPLE)) / SAMPLE
    v = rec["v"]
    ym = np.array([port_y(sh, l, r, np.zeros_like(c), a) for sh in s])
    yf = np.array([port_y(sh, l, r, c, a) for sh in s])
    rec["base"] = np.einsum("hij,hj->hi", ym, v) + s[:, None] * (v @ gport.T)
    rec["replay"] = np.einsum("hij,hj->hi", yf, v)
    rec["design"] = s[:, None, None] * 1e-12 * np.einsum("kij,hj->hik", b, v)


def realify(x):
    return np.concatenate((x.real, x.imag), axis=1)


def greedy(candidates, fj, q, count):
    selected = []
    p = np.eye(fj.shape[-1])
    pool = list(candidates)
    while pool and len(selected) < count:
        def utility(j):
            pj = p + fj[j]
            ld = np.linalg.slogdet(pj)[1]
            return ld if q is None else ld - np.linalg.slogdet(pj + q)[1]
        j = max(pool, key=utility)
        p += fj[j]
        pool.remove(j)
        selected.append(j)
    return selected


def predict(rec, z):
    return rec["base"] + rec["design"] @ z


def score(target, estimate, mask):
    y, dy = target[mask], (estimate-target)[mask]
    e, ref = np.linalg.norm(dy), np.linalg.norm(y)
    pe, pr = np.linalg.norm(dy, axis=0), np.linalg.norm(y, axis=0)
    return dict(pct=float(100*e/ref), abs_L2_mA=float(1e3*e), ref_L2_mA=float(1e3*ref),
                per_port_pct=dict(zip(CHANNELS, (100*pe/pr).tolist())),
                per_port_abs_L2_mA=dict(zip(CHANNELS, (1e3*pe).tolist())))


def energy_eigs(z):
    m = np.zeros((3, 3))
    for k, (i, j) in enumerate(PAIRS):
        m[i, j] = m[j, i] = z[k]
    return np.linalg.eigvalsh(m).tolist()


def compare(fs, paths, model, archive=None, last_cycle=False, *, budgets=(5, 10), port_floor_mA=0.0):
    h = np.arange(round(100000/fs), round(2000000/fs) + 1)
    f = fs * h
    h0, h2 = (record(p, fs, h, round(1/fs/SAMPLE) if last_cycle else None) for p in paths)
    for rec in (h0, h2):
        attach(rec, f, *model)
    if last_cycle:
        design = realify(h0["design"]).reshape(-1, 6)
        y = realify(h0["i"]-h0["base"]).ravel()
        scales = np.linalg.norm(design, axis=0)
        z = np.linalg.lstsq(design / scales, y, rcond=None)[0] / scales
        return score(h2["i"], predict(h2, z), f >= 1.1e6)
    high = f >= 1.1e6
    shared = high & (f % 100000 == 0)
    masks = dict(full=np.ones(len(f), dtype=bool), high=high, shared_high=shared)
    x = realify(h0["design"])
    y = realify(h0["i"]-h0["base"])
    fj = (PRIOR / NOISE)**2 * np.einsum("hxi,hxj->hij", x, x)
    g = x[shared].reshape(-1, 6)
    q = (PRIOR / GOAL_SCALE)**2 * g.T @ g
    cand = np.flatnonzero(h % 2 == 1)
    i_rms = np.linalg.norm(h0["i"], axis=1)
    v_rms = np.linalg.norm(h0["v"], axis=1)
    sens = np.linalg.norm(x, axis=(1, 2))
    weakest_i_mA = 1000*np.min(np.abs(h0["i"]), axis=1)
    passes = ((i_rms >= 10*NOISE) & (v_rms >= 0.10) & (sens*PRIOR >= 3*NOISE)
              & (weakest_i_mA >= port_floor_mA))
    usable = cand[passes[cand]]
    noise = np.random.default_rng(821201).normal(0, NOISE, size=(len(h), 8, TRIALS))
    runs = []

    def run(label, budget, ix):
        ix = np.asarray(ix, dtype=int)
        if len(ix) < budget:
            return dict(method=label, budget=budget, harmonics=h[ix].tolist(),
                        failure="fewer harmonics passed the assumed gate than the requested budget")
        if not len(ix):
            return dict(method=label, budget=budget, rank=0, harmonics=[], failure="no candidate passed")
        a = x[ix].reshape(-1, 6)
        sc = np.linalg.norm(a, axis=0)
        sc = np.where(sc > 0, sc, 1)
        a_scaled = a / sc
        sv = np.linalg.svd(a_scaled, compute_uv=False)
        rank = int(np.linalg.matrix_rank(a_scaled))
        result = dict(method=label, budget=budget, harmonics=h[ix].tolist(), frequencies_kHz=(f[ix]/1e3).tolist(),
                      rank=rank, singular_scaled=sv.tolist(), cond=float(sv[0]/sv[-1]) if rank == 6 else None,
                      min_selected_terminal_line_mA=float(weakest_i_mA[ix].min()),
                      selected_high_points=int(high[ix].sum()),
                      min_raw_singular_mA_per_pF=float(1e3*np.linalg.svd(a, compute_uv=False)[-1]))
        if rank < 6:
            return dict(result, failure="unidentifiable: rank below 6")
        y0 = y[ix].ravel()
        rhs = np.column_stack((y0, y0[:, None] + noise[ix].reshape(-1, TRIALS)))
        z = np.linalg.lstsq(a_scaled, rhs, rcond=None)[0] / sc[:, None]
        result.update(coeff_pF=z[:, 0].tolist(), M_eig_pF=energy_eigs(z[:, 0]),
                      coeff_noise_sd_pF=np.std(z[:, 1:], axis=1, ddof=1).tolist())
        pred = predict(h2, z[:, 0])
        result["H2"] = {}
        for name, mask in masks.items():
            d = score(h2["i"], pred, mask)
            dy = h2["base"][mask, :, None] + h2["design"][mask] @ z[:, 1:] - h2["i"][mask, :, None]
            err = 100 * np.linalg.norm(dy, axis=(0, 1)) / np.linalg.norm(h2["i"][mask])
            d["train_noise_median_pct"], d["train_noise_p95_pct"] = np.percentile(err, (50, 95)).tolist()
            result["H2"][name] = d
        if archive is not None:
            ref = archive
            mask = np.arange(1, 21) >= 11
            result["transfer_to_archived_100k_H2_high"] = score(ref["i"], predict(ref, z[:, 0]), mask)
        p = np.eye(6) + fj[ix].sum(axis=0)
        d0 = np.linalg.slogdet(np.eye(6)+q)[1]
        result["parameter_EIG_bits"] = float(np.linalg.slogdet(p)[1] / (2*np.log(2)))
        result["goal_EIG_bits"] = float((d0 + np.linalg.slogdet(p)[1]-np.linalg.slogdet(p+q)[1])/(2*np.log(2)))
        result["goal_posterior_residual_bits"] = float((np.linalg.slogdet(p+q)[1]-np.linalg.slogdet(p)[1])/(2*np.log(2)))
        return result

    for k in budgets:
        for label, ix in (("current", sorted(usable, key=lambda j: -i_rms[j])[:k]),
                          ("cap_sensitivity", sorted(usable, key=lambda j: -sens[j])[:k]),
                          ("Fisher_D", greedy(usable, fj, None, k)),
                          ("Goal_EIG", greedy(usable, fj, q, k))):
            runs.append(run(label, k, ix))
    runs += [run("all_odd", int(len(cand)), cand), run("threshold_odd", int(len(usable)), usable)]
    spec = [dict(h=int(h[j]), frequency_kHz=float(f[j]/1e3), V_L2=float(v_rms[j]),
                 I_L2_mA=float(i_rms[j]*1e3), I_energy_mA2=float((i_rms[j]*1e3)**2),
                 min_terminal_I_mA=float(weakest_i_mA[j]),
                 cap_sensitivity_mA_per_pF=float(sens[j]*1e3),
                 conditional_Fisher_trace=float(np.trace(fj[j])),
                 meets_assumed_gate=bool(h[j] % 2 and passes[j])) for j in range(len(h))]
    if fs == 100000:
        archive = h2
    return dict(fs_Hz=fs, odd_candidates=len(cand), odd_high=int(high[cand].sum()),
                odd_passing=int(passes[cand].sum()), odd_high_passing=int((high & passes)[cand].sum()),
                H0=dict(**h0["source"], cycle_delta_pct=h0["cycle_delta_pct"]),
                H2=dict(**h2["source"], cycle_delta_pct=h2["cycle_delta_pct"]),
                fixed_background={name: score(h2["i"], h2["base"], mask) for name, mask in masks.items()},
                full_teacher_replay={name: score(h2["i"], h2["replay"], mask) for name, mask in masks.items()},
                runs=runs, harmonics=spec), archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h0-20k", type=Path)
    p.add_argument("--h2-20k", type=Path)
    p.add_argument("--tag", default="results")
    args = p.parse_args()
    if bool(args.h0_20k) != bool(args.h2_20k):
        p.error("supply both held-in and held-out 20-kHz records")
    l, r, c, a = matrices()
    c = c + 1e-14*np.eye(58)
    hmap = modal_h(l, a)
    gport = hmap.T @ np.diag(c.sum(axis=1)) @ hmap
    model = l, r, c, a, gport, np.asarray(basis())
    historical = compare(100000, HISTORICAL, model, last_cycle=True)
    assert 1.5 < historical["pct"] < 1.65, historical
    case, archive = compare(100000, HISTORICAL, model)
    outcomes = [case]
    if args.h0_20k:
        outcomes.append(compare(20000, (args.h0_20k, args.h2_20k), model, archive=archive)[0])
    res = dict(historical_100k_H2_high=historical,
               assumptions=dict(real_or_imag_noise_A=NOISE, goal_scale_A=GOAL_SCALE,
                                selector_prior_scale_pF=PRIOR, trials=TRIALS),
               coeff_order=["Mpp", "Mss", "Mcc", "Mps", "Mpc", "Msc"], rates=outcomes)
    out = HERE/f"{args.tag}.json"
    out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    with (HERE/f"{args.tag}_harmonics.csv").open("w", newline="", encoding="utf-8") as fp:
        rows = [dict(fs_Hz=c["fs_Hz"], **r) for c in outcomes for r in c["harmonics"]]
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out)
    for c in outcomes:
        print(c["fs_Hz"], "odd/full, assumed gate:", c["odd_candidates"], c["odd_passing"],
              "cycles H0/H2:", c["H0"]["cycle_delta_pct"], c["H2"]["cycle_delta_pct"])
        for r in c["runs"]:
            if "H2" in r:
                print(r["method"], r["budget"], r["harmonics"],
                      "H2 % (full/high/shared/noisy high p95):",
                      *[round(r["H2"][b]["pct"], 3) for b in ("full", "high", "shared_high")],
                      round(r["H2"]["high"]["train_noise_p95_pct"], 3))
            else:
                print(r["method"], r["budget"], r["failure"])


if __name__ == "__main__":
    main()
