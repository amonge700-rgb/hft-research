"""LAB52: archived-H0 background-scale sensitivity; no fresh simulation or calibration.

The error variables are hypothetical errors in the *assumed* magnetic and
ground backgrounds. The observed DAB port currents remain untouched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parent
spec = importlib.util.spec_from_file_location(
    "lab51_run", WF / "LAB51_TOTAL_PORT_CURRENT_20261105/run.py")
assert spec and spec.loader
lab51 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab51)
FILES, basis, fit, matrices = lab51.FILES, lab51.basis, lab51.fit, lab51.matrices
modal_h, port_y, score = lab51.modal_h, lab51.port_y, lab51.score


def records():
    data = {}
    for name in ("H0", "H2", "H3"):
        path = FILES[name]
        raw = np.loadtxt(path, delimiter=",")
        assert raw.shape == (16001, 9) and np.isfinite(raw).all()
        assert abs(np.median(np.diff(raw[:, 0])) - 5e-9) < 1e-12
        last = raw[-2001:-1]
        data[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "v": np.fft.rfft(last[:, 1:5], axis=0)[1:21] / 2000,
            "obs": np.fft.rfft(last[:, 5:9], axis=0)[1:21] / 2000,
        }

    l, r, c_raw, a = matrices()
    c_full = c_raw + 1e-14 * np.eye(58)
    c_ground = np.diag(c_full.sum(axis=1))
    hmap = modal_h(l, a)
    gport = hmap.T @ c_ground @ hmap
    b = basis()
    sh = np.array([(1 - np.exp(-2j * np.pi * h * 1e5 * 5e-9)) / 5e-9
                   for h in range(1, 21)])
    ym = np.array([port_y(s, l, r, np.zeros_like(c_full), a) for s in sh])
    for rec in data.values():
        v = rec["v"]
        rec["mag"] = np.einsum("hij,hj->hi", ym, v)
        rec["ground"] = sh[:, None] * np.einsum("ij,hj->hi", gport, v)
        rec["design"] = np.stack([
            sh[:, None] * 1e-12 * np.einsum("ij,hj->hi", bj, v)
            for bj in b], axis=-1)
    return data


def solve(data, alpha, beta, ncol):
    """Fit H0 only, then freeze coefficients for H2/H3."""
    train = data["H0"]
    assumed0 = (1 + alpha) * train["mag"] + (1 + beta) * train["ground"]
    z, _ = fit(train["design"][:, :, :ncol], train["obs"] - assumed0)
    predictions = {}
    for name in ("H2", "H3"):
        rec = data[name]
        predictions[name] = ((1 + alpha) * rec["mag"]
                             + (1 + beta) * rec["ground"]
                             + np.einsum("hij,j->hi", rec["design"][:, :, :ncol], z))
    return z, predictions


def norm_pct(data, name, prediction):
    sl = slice(10, 20)  # prespecified H11--20 held-out scoring band
    return score(data[name]["obs"][sl], prediction[sl])["relative_error_pct"]


def cm_pct(data, name, prediction, side):
    sl = slice(10, 20)
    vector = np.array([1., 1., 0., 0.] if side == "primary" else [0., 0., 1., 1.])
    return score(data[name]["obs"][sl] @ vector,
                 prediction[sl] @ vector)["relative_error_pct"]


def roots_quadratic(a, b, c):
    if abs(a) < 1e-12:
        return [] if abs(b) < 1e-12 else [-c / b]
    disc = b * b - 4 * a * c
    return [] if disc < 0 else sorted([(-b - np.sqrt(disc)) / (2 * a),
                                        (-b + np.sqrt(disc)) / (2 * a)])


def energy_minimum(data, alpha, beta):
    z, _ = solve(data, alpha, beta, 6)
    m = np.array([[z[0], z[3], z[4]],
                  [z[3], z[1], z[5]],
                  [z[4], z[5], z[2]]])
    return float(np.linalg.eigvalsh(m)[0])


def positive_magnetic_energy_crossing(data):
    assert energy_minimum(data, 0, 0) > 0
    lo, hi = 0., 0.01
    assert energy_minimum(data, hi, 0) < 0
    for _ in range(60):
        mid = (lo + hi) / 2
        if energy_minimum(data, mid, 0) > 0:
            lo = mid
        else:
            hi = mid
    return 100 * (lo + hi) / 2


def threshold(data, name, nuisance, criterion, limit=5.0):
    """Exact one-axis crossings, because LS and frozen prediction are affine."""
    sl = slice(10, 20)
    obs = data[name]["obs"][sl]
    ref2 = float(np.vdot(obs, obs).real)
    direction = (1., 0.) if nuisance == "magnetic" else (0., 1.)
    residuals = {}
    for ncol in (3, 6):
        _, p0 = solve(data, 0, 0, ncol)
        _, p1 = solve(data, *direction, ncol)
        residuals[ncol] = (obs - p0[name][sl], p0[name][sl] - p1[name][sl])

    def coefficients(ncol):
        e, d = residuals[ncol]
        return (float(np.vdot(d, d).real),
                float(2 * np.vdot(e, d).real),
                float(np.vdot(e, e).real))

    a6, b6, c6 = coefficients(6)
    if criterion == "M2_vs_M1":
        a3, b3, c3 = coefficients(3)
        roots = roots_quadratic(a6-a3, b6-b3, c6-c3)
    else:
        roots = roots_quadratic(a6, b6, c6 - (limit / 100)**2 * ref2)
    negative = max((x for x in roots if x < 0), default=None)
    positive = min((x for x in roots if x > 0), default=None)
    return {"negative_pct": None if negative is None else 100 * negative,
            "positive_pct": None if positive is None else 100 * positive}


def main():
    data = records()
    result = {
        "protocol": "H0 H1--20 fit, H2/H3 H11--20 frozen score; 5 ns BE; stored waveform only.",
        "input_sha256": {k: v["sha256"] for k, v in data.items()},
        "warning": "Synthetic common scale errors in teacher-derived backgrounds; NOT independent calibration or hardware evidence.",
        "uncertainty_definition": "Assumed background=(1+alpha)*teacher_magnetic+(1+beta)*teacher_projected_ground in both H0 fit and H2/H3 prediction; measured currents fixed.",
        "one_axis": {}, "crossings": {}, "component_norms": {},
        "positive_magnetic_scale_at_energy_loss_pct": positive_magnetic_energy_crossing(data),
    }
    for name, rec in data.items():
        sl = slice(0, 20) if name == "H0" else slice(10, 20)
        obs = rec["obs"][sl]
        cm = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
        result["component_norms"][name] = {
            component: {
                "four_terminal_pct_of_observation": float(100*np.linalg.norm(rec[component][sl])/np.linalg.norm(obs)),
                "two_CM_pct_of_observation": float(100*np.linalg.norm(rec[component][sl]@cm.T)/np.linalg.norm(obs@cm.T)),
            } for component in ("mag", "ground")}
    for nuisance in ("magnetic", "ground"):
        result["one_axis"][nuisance] = {}
        percents = ((-1, -0.5, -0.1, 0, 0.1, 0.5, 1) if nuisance == "magnetic"
                    else (-20, -10, -1, 0, 1, 10, 20))
        for percent in percents:
            alpha, beta = ((percent / 100, 0) if nuisance == "magnetic"
                           else (0, percent / 100))
            row = {}
            for ncol in (3, 6):
                z, pred = solve(data, alpha, beta, ncol)
                row[f"M{ncol}"] = {"coefficients_pF": z.tolist()}
                if ncol == 6:
                    m = np.array([[z[0], z[3], z[4]],
                                  [z[3], z[1], z[5]],
                                  [z[4], z[5], z[2]]])
                    row[f"M{ncol}"]["minimum_energy_eigenvalue_pF"] = float(np.linalg.eigvalsh(m)[0])
                for name in ("H2", "H3"):
                    row[f"M{ncol}"][f"{name}_error_pct"] = norm_pct(data, name, pred[name])
                    for side in ("primary", "secondary"):
                        row[f"M{ncol}"][f"{name}_{side}_CM_error_pct"] = cm_pct(data, name, pred[name], side)
            result["one_axis"][nuisance][str(percent)] = row
        result["crossings"][nuisance] = {
            name: {criterion: threshold(data, name, nuisance, criterion)
                   for criterion in ("M2_vs_M1", "M2_5pct")}
            for name in ("H2", "H3")}

    # Check at zero against the archived fixed-background experiment.
    previous = json.loads((WF / "LAB51_TOTAL_PORT_CURRENT_20261105/results.json").read_text(encoding="utf-8"))
    for name in ("H2", "H3"):
        for ncol, label in ((3, "M1_diagonal3"), (6, "M2_six6")):
            expected = previous["scores"][name]["h11_20"][label]["four_terminal"]["relative_error_pct"]
            actual = result["one_axis"]["magnetic"]["0"][f"M{ncol}"][f"{name}_error_pct"]
            assert abs(actual - expected) < 1e-8, (name, ncol, actual, expected)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for nuisance, cases in result["crossings"].items():
        print(nuisance, json.dumps(cases, ensure_ascii=False))


if __name__ == "__main__":
    main()
