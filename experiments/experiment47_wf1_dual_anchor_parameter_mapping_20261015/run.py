"""Project verified turn-level Maxwell matrices to a fixed two-port 3-C model."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "experiment45_comsol_teacher_validation_20261013" / "results"
OUT = ROOT / "results"
PROFILE = (np.arange(4) + 0.5) / 4


def read_c(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    c = np.array([[float(x) for x in row[1:]] for row in rows[1:]])
    assert c.shape == (8, 8) and np.all(np.isfinite(c))
    assert np.max(np.abs(c - c.T)) / np.max(np.abs(c)) < 1e-10
    assert np.min(np.diag(c)) > 0
    assert np.max(c - np.diag(np.diag(c))) < 1e-18
    return c


def project(c: np.ndarray, wp: np.ndarray, ws: np.ndarray) -> tuple[float, float, float, float]:
    e = np.zeros((8, 2))
    e[:4, 0], e[4:, 1] = wp, ws
    c2 = e.T @ c @ e
    u = np.array([0.37, -0.83])
    relative_energy_error = abs(u @ c2 @ u - (e @ u) @ c @ (e @ u)) / (u @ c2 @ u)
    assert relative_energy_error < 1e-12
    cps = -c2[0, 1]
    cp, cs = c2[0, 0] - cps, c2[1, 1] - cps
    assert min(cp, cs, cps) > 0
    # Direct weighted mutual sum must agree with the projected off-diagonal.
    assert abs(cps + wp @ c[:4, 4:] @ ws) < 1e-24
    return cp * 1e12, cs * 1e12, cps * 1e12, relative_energy_error


def main() -> None:
    manifest = json.loads((SOURCE / "verified_dense_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["teacher_count"] == 7
    rows = []
    for item in manifest["teachers"]:
        label = item["label"]
        c = read_c(SOURCE / f"{label}_dense2p5" / "C.csv")
        cx_pf = -c[:4, 4:].sum() * 1e12
        assert cx_pf > 0
        for profile, wp, ws in [
            ("both_shorted", np.ones(4), np.ones(4)),
            ("linear_same", PROFILE, PROFILE),
            ("linear_reverse", PROFILE, PROFILE[::-1]),
        ]:
            cp, cs, cps, energy_error = project(c, wp, ws)
            if profile == "both_shorted":
                assert abs(cps / cx_pf - 1) < 1e-12
            rows.append(dict(device=label, profile=profile, Cx_pF=cx_pf,
                             Cp_pF=cp, Cs_pF=cs, Cps_pF=cps,
                             Cps_over_Cx=cps / cx_pf, energy_relative_error=energy_error))
    OUT.mkdir(exist_ok=True)
    with (OUT / "mapping.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_profile = {}
    for profile in ("both_shorted", "linear_same", "linear_reverse"):
        selected = [r for r in rows if r["profile"] == profile]
        ratios = np.array([r["Cps_over_Cx"] for r in selected])
        by_profile[profile] = dict(min=float(ratios.min()), median=float(np.median(ratios)),
                                   max=float(ratios.max()))
    summary = dict(experiment="EXP-047", teacher_count=7, profile_count=3,
                   max_energy_relative_error=max(r["energy_relative_error"] for r in rows),
                   baseline_Cx_pF=next(r["Cx_pF"] for r in rows if r["device"] == "open_baseline"),
                   baseline_Cps_pF={r["profile"]: r["Cps_pF"] for r in rows if r["device"] == "open_baseline"},
                   ratios=by_profile,
                   same_target_unconditionally=all(abs(r["Cps_over_Cx"] - 1) <= .05 for r in rows),
                   scope="Static Maxwell C projection with assumed turn potentials; no PWM or hardware inference")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
