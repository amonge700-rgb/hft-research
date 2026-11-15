"""Paired noisy fits for EXP-038; original EXP-037 fitter is unchanged."""
import csv
import json
import time
import numpy as np

import run as z

a, b, x, e = z.a, z.b, z.x, z.e
OUT = z.OUT
SEEDS = list(range(100, 120))


def main():
    start = time.time()
    rows = []
    for sp, ss in z.CASES:
        v = z.voltage(sp, ss)
        b.CAP = z.cap_basis(v)
        b.DV = np.fft.rfft(np.array([v[0] - v[1], v[2] - v[3]]))[:, 1:len(e.FK) + 1].T
        for index, name in enumerate(x.names):
            d = e.load_device(name)
            c, _, _ = x.projected(d)
            truth, _, _ = x.decompose(c)
            true_l = b.B.T @ d["L"] @ b.B
            for seed in SEEDS:
                rng = np.random.default_rng(380000 + index * 1000 + seed)
                ri = rng.uniform(-1, 1, 8)
                si = rng.uniform(-1, 1, 8)
                rt = rng.uniform(-1, 1, 2)
                gt = rng.normal(0, .001, (4, 1))
                noise = rng.normal(size=(4, e.N)) * e.NOISE[:, None]
                rs = 1 + .05 * rt
                dtrue = dict(d)
                dtrue["L"] = d["L"]
                # Teacher resistance is independently perturbed, using the complete winding network.
                rsec = np.r_[np.full(4, .003 * rs[0]), np.full(4, .003 * rs[1])]
                cfull = e.capacitance(dtrue, np.zeros(5))
                w = 2j * np.pi * e.FK
                zz = np.diag(rsec)[None] + w[:, None, None] * dtrue["L"]
                yn = e.A[None] @ np.linalg.solve(zz, np.broadcast_to(e.A.T, (len(w), 8, 10))) + w[:, None, None] * cfull
                vv = np.fft.rfft(v)[:, 1:len(w) + 1].T
                yi = yn[:, e.INNER][:, :, e.INNER]
                yip = yn[:, e.INNER][:, :, e.PORT]
                vi = np.linalg.solve(yi, -yip @ vv[:, :, None])
                ip = (yn[:, e.PORT][:, :, e.PORT] @ vv[:, :, None] +
                      yn[:, e.PORT][:, :, e.INNER] @ vi)[:, :, 0]
                ft = np.zeros((4, e.N // 2 + 1), complex)
                ft[:, 1:len(w) + 1] = (ip @ e.MODE.T).T
                teacher = e.sensor(np.fft.irfft(ft, n=e.N))
                obs = teacher * (1 + gt) + noise
                dl = np.sqrt(1 + .01 * ri)
                dnom = dict(d, L=d["L"] * dl[:, None] * dl[None, :])
                hh = x.harmonic_map(dnom)
                gmat = np.zeros((10, 10))
                gmat[e.MAP, e.MAP] = d["ref"] * (1 + .1 * si)
                g4 = hh.T @ gmat @ hh
                background = x.capacitive(g4, v)
                coeff, gain, lest, pred, niter, cost = b.fit(obs, b.B.T @ dnom["L"] @ b.B,
                                                               background, fit_resistance=True)
                cm = x.to_matrix(coeff[:6])
                caps, _, _ = x.decompose(cm)
                err = 100 * np.abs(caps / truth - 1)
                wrms = np.sqrt(np.mean(((pred - obs)[:, x.HOLD] / e.NOISE[:, None]) ** 2))
                physical = (np.linalg.eigvalsh(cm).min() > 0 and
                            np.linalg.eigvalsh(g4 + np.diag(coeff[6:] * 1e-12)).min() >= 0 and
                            max(abs(gain)) <= .005)
                rows.append(dict(device=name, seed=seed, skew_primary_ns=sp, skew_secondary_ns=ss,
                                 Cx_error_pct=float(err[0]), Cd1_error_pct=float(err[1]),
                                 Cd2_error_pct=float(err[2]), held_measured_wrms=float(wrms),
                                 physical=bool(physical), accepted=bool(physical and wrms <= 1.3),
                                 iterations=niter, objective=cost,
                                 estimated_cap_coefficients_pF=json.dumps(coeff[:6].tolist())))
        print(f"fits: ({sp},{ss}) ns, {len(rows)} total, {time.time()-start:.1f} s", flush=True)
    with (OUT / "fit_trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for sp, ss in z.CASES:
        subset = [r for r in rows if (r["skew_primary_ns"], r["skew_secondary_ns"]) == (sp, ss)]
        summary.append(dict(skew_primary_ns=sp, skew_secondary_ns=ss, n=len(subset),
                            error_p95_pct={k:float(np.percentile([r[k] for r in subset], 95))
                                           for k in ["Cx_error_pct", "Cd1_error_pct", "Cd2_error_pct"]},
                            physical_rate=float(np.mean([r["physical"] for r in subset])),
                            accepted_rate=float(np.mean([r["accepted"] for r in subset])),
                            false_accept_count=sum(r["accepted"] and max(r[k] for k in
                                                   ["Cx_error_pct", "Cd1_error_pct", "Cd2_error_pct"]) > 10
                                                   for r in subset)))
    (OUT / "fit_summary.json").write_text(json.dumps(dict(seeds=SEEDS, rows=len(rows),
                                                          elapsed_s=time.time()-start,
                                                          summary=summary), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
