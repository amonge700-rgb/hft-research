"""Audit the EXP-033 fixed-ratio prior against existing COMSOL 8x8 matrices.

This is a quasi-electrostatic, prescribed linear turn-potential projection.
It does not solve DAB switching, winding dynamics, or terminal Kron reduction.
"""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / "experiment21_comsol_gnn_minimal_20260916" / "data" / "comsol_teachers"
OUT = HERE / "results" / "comsol_prior_audit.csv"


def matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        labels = next(reader)[1:]
        rows = list(reader)
    assert labels == ["P1", "P2", "P3", "P4", "S1", "S2", "S3", "S4"]
    assert [r[0] for r in rows] == labels
    c = np.array([[float(x) for x in r[1:]] for r in rows])
    assert c.shape == (8, 8) and np.allclose(c, c.T, atol=1e-24, rtol=1e-10)
    return c * 1e12  # F -> pF


def features(c):
    # At a fast edge, assume the four conductor/turn potentials are fixed at
    # equally spaced winding midpoints, symmetric about winding common mode.
    w = np.array([3, 1, -1, -3]) / 8
    t = np.zeros((8, 2)); t[:4, 0] = w; t[4:, 1] = w
    s = np.zeros((2, 8)); s[0, :4] = 1; s[1, 4:] = 1
    h = s @ c @ t
    a = -h[1, 0]; b = -h[0, 1]
    gp = 2 * (h[0, 0] + h[1, 0])
    gs = 2 * (h[1, 1] + h[0, 1])
    cross = -c[:4, 4:]
    assert np.min(cross) >= -1e-8
    ct = cross.sum()
    return dict(true_cross_C_pF=ct, a_pF=a, b_pF=b, gp_pF=gp, gs_pF=gs,
                rp=2*a/ct, rs=2*b/ct, hpp_pF=h[0, 0], hps_pF=h[0, 1],
                hsp_pF=h[1, 0], hss_pF=h[1, 1])


def main():
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    rows = []
    for entry in entries:
        row = {k: entry[k] for k in ["sample_id", "g_ps_mm", "g_turn_mm", "z_offset_s_mm"]}
        row.update(features(matrix(DATA / entry["sample_id"] / "C.csv")))
        rows.append(row)
    assert len(rows) == 12
    # Calibrate on one asymmetric geometry. A symmetric sample has nearly zero
    # signed response and cannot be used to calibrate a ratio stably.
    reference = next(r for r in rows if r["sample_id"] == "g01_gps1_gt0p15_zo0p625")
    rp0, rs0 = reference["rp"], reference["rs"]
    for row in rows:
        ca = 2*row["a_pF"]/rp0 if abs(rp0)>1e-9 else float("nan")
        cb = 2*row["b_pF"]/rs0 if abs(rs0)>1e-9 else float("nan")
        row["calibrated_C_pF"] = (ca+cb)/2
        row["calibrated_C_error_pct"] = abs(row["calibrated_C_pF"]-row["true_cross_C_pF"])/row["true_cross_C_pF"]*100
        row["ratio_mismatch_pct"] = abs(ca-cb)/max((abs(ca)+abs(cb))/2, 1e-12)*100
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = {
        "n_geometries": len(rows), "calibration_sample": reference["sample_id"],
        "rp_calibrated": rp0, "rs_calibrated": rs0,
        "cross_C_range_pF": [min(r["true_cross_C_pF"] for r in rows), max(r["true_cross_C_pF"] for r in rows)],
        "rp_range": [min(r["rp"] for r in rows), max(r["rp"] for r in rows)],
        "rs_range": [min(r["rs"] for r in rows), max(r["rs"] for r in rows)],
        "calibrated_C_error_max_pct": max(r["calibrated_C_error_pct"] for r in rows),
        "calibrated_C_error_median_pct": float(np.median([r["calibrated_C_error_pct"] for r in rows])),
        "ratio_mismatch_max_pct": max(r["ratio_mismatch_pct"] for r in rows),
        "ratio_gate_15pct_false_accept_count": int(sum(r["ratio_mismatch_pct"]<15 and r["calibrated_C_error_pct"]>10 for r in rows)),
    }
    (OUT.parent / "comsol_prior_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
