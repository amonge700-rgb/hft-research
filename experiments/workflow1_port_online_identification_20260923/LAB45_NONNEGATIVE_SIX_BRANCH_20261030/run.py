"""Nonnegative six-branch comparison on frozen H0/H2/H3 DAB data."""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H0 = ROOT / "LAB38_FOUR_CURRENT_DAB_20261026"
H2 = ROOT / "LAB42_CM_PAPER_PLAN_AUDIT_20261028"
H3 = ROOT / "LAB43_CM_POWER_CONDITION_20261028"
sys.path.insert(0, str(H3))
from score_power2 import forward, matrices, norm, realify, spectrum  # noqa: E402
sys.path.insert(0, str(ROOT / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import T, basis, matrix_from_z, modal_h  # noqa: E402

EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
BANDS = {"h1_20": slice(0, 20), "h11_20": slice(10, 20),
         "h21_40": slice(20, 40), "h1_40": slice(0, 40)}
MODES = {"primary_CM": [1, 1, 0, 0], "secondary_CM": [0, 0, 1, 1],
         "primary_DM": [.5, -.5, 0, 0], "secondary_DM": [0, 0, .5, -.5]}


def branch_basis():
    result = []
    for i, j in EDGES:
        b = np.eye(4)[i] - np.eye(4)[j]
        result.append(np.outer(b, b))
    return np.asarray(result)


def signed_branches(z):
    k = T.T @ matrix_from_z(z) @ T
    return np.asarray([-k[i, j] for i, j in EDGES]), k


def nnls_small(x, y):
    """Exact six-variable active-face enumeration; no SciPy dependency."""
    scale = np.linalg.norm(x, axis=0)
    assert np.all(scale > 0)
    xs = x / scale
    best_u, best_cost = np.zeros(x.shape[1]), float(y @ y)
    for size in range(1, x.shape[1] + 1):
        for active in combinations(range(x.shape[1]), size):
            ua = np.linalg.lstsq(xs[:, active], y, rcond=None)[0]
            if np.min(ua) < -1e-10 * max(1.0, np.max(np.abs(ua))):
                continue
            candidate = np.zeros(x.shape[1])
            candidate[list(active)] = np.maximum(ua, 0)
            cost = float(np.linalg.norm(xs @ candidate - y) ** 2)
            if cost < best_cost:
                best_u, best_cost = candidate, cost
    grad = xs.T @ (xs @ best_u - y)
    assert np.max(np.abs(grad[best_u > 1e-8])) < 1e-7 * max(1., norm(y))
    if np.any(best_u <= 1e-8):
        assert np.min(grad[best_u <= 1e-8]) >= -1e-7 * max(1., norm(y))
    return best_u / scale


def metrics(obs, pred, mag, ground, sl):
    o, p = obs[sl], pred[sl]
    out = {"four_current_absolute_A": norm(o-p),
           "four_current_relative": norm(o-p)/norm(o),
           "capacitive_increment_relative": norm(o-p)/norm(o-mag[sl]-ground[sl])}
    for name, weights in MODES.items():
        w = np.asarray(weights)
        ref, err = norm(o @ w), norm((o-p) @ w)
        out[name] = {"observed_norm_A": ref, "absolute_error_A": err,
                     "relative_error": err/ref if ref else None}
    return out


def main():
    paths = {"H0": H0 / "closedloop_80us_5ns_four_current.csv",
             "H2": H2 / "closedloop_80us_5ns_four_current_bus110.csv",
             "H3": H3 / "closedloop_80us_5ns_four_current_power2.csv"}
    archive = json.loads((H0 / "results.json").read_text(encoding="utf-8"))
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    assert hashes["H0"] == archive["input_sha256"]
    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14*np.eye(58)
    gnode = np.diag(c.sum(axis=1))
    hmap = modal_h(l, a)
    gport = hmap.T @ gnode @ hmap
    modal_bases, branch_bases = basis(), branch_basis()
    data = {}
    for key, path in paths.items():
        dt, f0, v, obs = spectrum(path)
        mag, full, ground, xm = forward(v, f0, dt, l, r, c, a, gport, modal_bases)
        _, _, _, xb = forward(v, f0, dt, l, r, c, a, gport, branch_bases)
        data[key] = (obs, mag, full, ground, xm, xb)
    obs, mag, _, ground, xm, xb = data["H0"]
    target = obs[:20] - mag[:20] - ground[:20]
    y = np.r_[target.real.ravel(), target.imag.ravel()]
    x = realify(xm[:20])
    scale = np.linalg.norm(x, axis=0)
    z = np.linalg.lstsq(x/scale, y, rcond=None)[0]/scale
    signed, k = signed_branches(z)
    branch_x = realify(xb[:20])
    scale_b = np.linalg.norm(branch_x, axis=0)
    unconstrained = np.linalg.lstsq(branch_x/scale_b, y, rcond=None)[0]/scale_b
    assert norm(branch_x @ signed-x @ z) / norm(x @ z) < 1e-10
    assert norm(unconstrained-signed) < 1e-5
    b = nnls_small(branch_x, y)
    c3 = np.zeros(6)
    c3[:3] = nnls_small(x[:, :3], y)
    scores = {}
    equivalence_max = 0.
    for condition, (observed, magnetic, full, grounded, design_m, design_b) in data.items():
        pred_a = magnetic + grounded + np.einsum("hij,j->hi", design_m, z)
        pred_b_signed = magnetic + grounded + np.einsum("hij,j->hi", design_b, signed)
        equivalence_max = max(equivalence_max, norm(pred_a-pred_b_signed))
        assert norm(pred_a-pred_b_signed) < 1e-10 * max(1., norm(pred_a))
        pred = {"A_modal": pred_a,
                "B_nonnegative_branches": magnetic + grounded + np.einsum("hij,j->hi", design_b, b),
                "C_three_diagonal": magnetic + grounded + np.einsum("hij,j->hi", design_m, c3)}
        scores[condition] = {band: {label: metrics(observed, candidate, magnetic, grounded, sl)
                                     for label, candidate in pred.items()}
                             for band, sl in BANDS.items()}
    answer = {"input_sha256": hashes, "training": "H0 last period, 100 kHz harmonics h1-20 (0.1-2 MHz)",
              "prediction": "H2/H3 coefficients frozen; only their four terminal voltages supplied",
              "branch_order": [f"C{i+1}{j+1}" for i, j in EDGES],
              "A_z_modal_pF": z.tolist(), "A_M_eigenvalues_pF": np.linalg.eigvalsh(matrix_from_z(z)).tolist(),
              "A_signed_branch_pF": signed.tolist(), "A_to_unconstrained_branch_max_abs_pF": float(np.max(np.abs(signed-unconstrained))),
              "A_to_signed_branch_max_prediction_norm_A": equivalence_max,
              "B_nonnegative_branch_pF": b.tolist(), "B_zero_branches": [f"C{i+1}{j+1}" for (i,j), value in zip(EDGES,b) if value < 1e-8],
              "C_three_diagonal_modal_pF": c3[:3].tolist(),
              "H0_design_singular_values_modal": np.linalg.svd(x, compute_uv=False).tolist(),
              "H0_design_singular_values_branch": np.linalg.svd(branch_x, compute_uv=False).tolist(),
              "scores": scores,
              "caveat": "56-turn simulation and oracle magnetic/ground background; branch values are constrained port equivalents, not independently verified physical capacitances."}
    (HERE / "results.json").write_text(json.dumps(answer, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"B_pF": answer["B_nonnegative_branch_pF"],
                      "B_zero": answer["B_zero_branches"],
                      "equivalence_max_A": equivalence_max,
                      "H2_CM": {m: {key: scores["H2"]["h1_20"][m][key]["relative_error"]
                                     for key in ("primary_CM", "secondary_CM")} for m in pred},
                      "H3_CM": {m: {key: scores["H3"]["h1_20"][m][key]["relative_error"]
                                     for key in ("primary_CM", "secondary_CM")} for m in pred}}, indent=2))


if __name__ == "__main__":
    main()
