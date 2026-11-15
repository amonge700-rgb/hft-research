"""EXP-038: frozen-model skew and 19-coordinate information audit.

No COMSOL solve, no injected physical measurement, and no hardware claim.
The source EXP-034/036/037 files are imported read-only. All output is local.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
P37 = BASE / "experiment37_background_uncertainty_20260930"
sys.path.insert(0, str(P37))
previous_run = sys.modules.get("run")
spec37 = importlib.util.spec_from_file_location("exp37_run", P37 / "run.py")
exp37_run = importlib.util.module_from_spec(spec37)
spec37.loader.exec_module(exp37_run)
sys.modules["run"] = exp37_run
spec = importlib.util.spec_from_file_location("exp37_joint", P37 / "joint_background.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
if previous_run is None:
    del sys.modules["run"]
else:
    sys.modules["run"] = previous_run
a, x, e = b.a, b.x, b.e
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

CASES = [(0, 0), (10, 10), (20, 20), (20, 30), (30, 30)]
NOISE = e.NOISE
TRAIN = b.TRAIN
SCALE = np.r_[np.ones(6), np.ones(4), np.full(3, .01), np.full(2, .05), np.full(4, .001)]
assert len(SCALE) == 19


def voltage(skew_p_ns: int, skew_s_ns: int) -> np.ndarray:
    def edge(phase):
        return np.tanh(np.sin(2 * np.pi * e.FS * (e.T - phase)) / (2 * np.pi * e.FS * 40e-9 / 2.197))

    phase_s = 1 / e.FS / 12
    v = np.array([
        1 + edge(0),
        1 - edge(skew_p_ns * 1e-9),
        1 + edge(phase_s),
        1 - edge(phase_s + skew_s_ns * 1e-9),
    ]) * 24
    spectrum = np.fft.rfft(v)
    spectrum[:, ~e.KEEP] = 0
    return np.fft.irfft(spectrum, n=e.N)


def cap_basis(v):
    cc = np.stack([x.capacitive(x.T.T @ basis @ x.T * 1e-12, v) for basis in x.BASE], axis=-1)
    gg = np.zeros((4, e.N, 4))
    for j in range(4):
        mat = np.zeros((4, 4))
        mat[j, j] = 1e-12
        gg[:, :, j] = x.capacitive(mat, v)
    return np.concatenate([cc, gg], axis=-1)


def fixed_interwinding_common_mode(v):
    """Preserve both differential drives but set the winding-mean difference to zero."""
    dp, ds = v[0] - v[1], v[2] - v[3]
    mean = (v[0] + v[1] + v[2] + v[3]) / 4
    return np.array([mean + dp / 2, mean - dp / 2,
                     mean + ds / 2, mean - ds / 2])


def magnetic(v, lport, resistance=None):
    if resistance is None:
        resistance = .012 * np.eye(2)
    dv = np.fft.rfft(np.array([v[0] - v[1], v[2] - v[3]]))[:, 1:len(e.FK) + 1].T
    yy = np.linalg.solve(resistance[None] + b.W[:, None, None] * lport, dv[:, :, None])[:, :, 0]
    ft = np.zeros((4, e.N // 2 + 1), complex)
    ft[:2, 1:len(e.FK) + 1] = yy.T * b.H
    return np.fft.irfft(ft, n=e.N)


def whiten(j, ids=TRAIN):
    return (j[:, ids, :] / NOISE[:, None, None]).reshape(-1, j.shape[-1])


def spectrum(j):
    return np.linalg.svd(j, compute_uv=False)


def residualized_cap(j19):
    jc, jn = j19[:, :6], j19[:, 6:]
    uu, ss, _ = np.linalg.svd(jn, full_matrices=False)
    keep = ss > ss[0] * 1e-10
    return jc - uu[:, keep] @ (uu[:, keep].T @ jc), int(keep.sum()), ss


def jacobian19(v, d, cap10):
    c3, ground, _ = x.projected(d)
    coeff6 = np.array([c3[i, j] / 1e-12 for i, j in x.PAIRS])
    lport = b.B.T @ d["L"] @ b.B
    # The gain column uses the whole predicted current, including projected ground.
    model = magnetic(v, lport) + x.capacitive(x.T.T @ c3 @ x.T + ground, v)
    jm = np.empty((4, e.N, 5))
    ch = np.linalg.cholesky(lport)
    for k in range(5):
        q = np.zeros(5)
        q[k] = 1e-5
        lp = b.makeL(ch, q)
        rr = .012 * np.diag(np.exp(q[3:5]))
        jm[:, :, k] = (magnetic(v, lp, rr) - magnetic(v, lport)) / 1e-5
    jg = np.zeros((4, e.N, 4))
    for k in range(4):
        jg[k, :, k] = model[k]
    j = np.concatenate([cap10, jm, jg], axis=-1)
    return whiten(j) * SCALE, coeff6


def run():
    rows = []
    cap_rows = []
    for sp, ss in CASES:
        v = voltage(sp, ss)
        cap10 = cap_basis(v)
        jc = whiten(cap10[:, :, :6])
        six = spectrum(jc)
        event_jc = whiten(cap10[:, :, :6], x.FIT)
        event_six = spectrum(event_jc)
        cap_rows.append(dict(skew_primary_ns=sp, skew_secondary_ns=ss,
                             singular_values=six.tolist(), matrix_rank=int(np.linalg.matrix_rank(jc)),
                             event_only_singular_values=event_six.tolist(),
                             event_only_rank=int(np.linalg.matrix_rank(event_jc)),
                             common_mode_span_V=float(np.ptp((v[0] + v[1] - v[2] - v[3]) / 2))))
        for name in x.names:
            d = e.load_device(name)
            j19, coeff = jacobian19(v, d, cap10)
            data_sv = spectrum(j19)
            cond_j, nuisance_rank, nuisance_sv = residualized_cap(j19)
            conditional_sv = spectrum(cond_j)
            jp = np.vstack([j19, np.c_[np.zeros((4, 15)), np.eye(4)]])
            prior_sv = spectrum(jp)
            rows.append(dict(device=name, skew_primary_ns=sp, skew_secondary_ns=ss,
                             data_singular_values=data_sv.tolist(),
                             prior_singular_values=prior_sv.tolist(),
                             conditional_cap_singular_values=conditional_sv.tolist(),
                             nuisance_rank=nuisance_rank,
                             nuisance_min_singular=float(nuisance_sv[-1]),
                             true_cap_coefficients_pF=coeff.tolist()))
        print(f"skew=({sp},{ss}) ns, cap rank={cap_rows[-1]['matrix_rank']}, s6={six[-1]:.4g}", flush=True)
    v_control = fixed_interwinding_common_mode(voltage(20, 30))
    control_j = whiten(cap_basis(v_control)[:, :, :6])
    event_control_j = whiten(cap_basis(v_control)[:, :, :6], x.FIT)
    control_sv = spectrum(control_j)
    control = dict(source_skew_primary_ns=20, source_skew_secondary_ns=30,
                   preserved_differential_max_abs_V=float(max(
                       np.max(abs((v_control[0]-v_control[1])-(voltage(20,30)[0]-voltage(20,30)[1]))),
                       np.max(abs((v_control[2]-v_control[3])-(voltage(20,30)[2]-voltage(20,30)[3]))))),
                   rank=int(np.linalg.matrix_rank(control_j)), singular_values=control_sv.tolist(),
                   event_only_rank=int(np.linalg.matrix_rank(event_control_j)),
                   event_only_singular_values=spectrum(event_control_j).tolist())
    (OUT / "fixed_cm_control.json").write_text(json.dumps(control, indent=2), encoding="utf-8")
    with (OUT / "cap_spectrum.json").open("w", encoding="utf-8") as f:
        json.dump(cap_rows, f, indent=2)
    with (OUT / "joint_spectrum.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["skew_primary_ns", "skew_secondary_ns", "rank6", "s6", "s6_over_s1",
                  "median_conditional_s6", "min_conditional_s6", "median_data_s19", "median_prior_s19"]
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for c in cap_rows:
            subset = [r for r in rows if (r["skew_primary_ns"], r["skew_secondary_ns"]) ==
                      (c["skew_primary_ns"], c["skew_secondary_ns"])]
            vals = [r["conditional_cap_singular_values"][-1] for r in subset]
            w.writerow(dict(skew_primary_ns=c["skew_primary_ns"], skew_secondary_ns=c["skew_secondary_ns"],
                            rank6=c["matrix_rank"], s6=c["singular_values"][-1],
                            s6_over_s1=c["singular_values"][-1] / c["singular_values"][0],
                            median_conditional_s6=float(np.median(vals)), min_conditional_s6=float(min(vals)),
                            median_data_s19=float(np.median([r["data_singular_values"][-1] for r in subset])),
                            median_prior_s19=float(np.median([r["prior_singular_values"][-1] for r in subset]))))


if __name__ == "__main__":
    run()
