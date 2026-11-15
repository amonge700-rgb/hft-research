"""Freeze COMSOL matrix data as CSV, with a midpoint energy check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = Path(r"D:\高频变压器\hft-worktrees\experiments\experiments\experiment45_comsol_teacher_validation_20261013\results\open_baseline_dense2p5")
LSOURCE = SOURCE.parent / "open_baseline_fine" / "L.csv"


def matrix(path: Path) -> np.ndarray:
    value = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 9))
    assert value.shape == (8, 8) and np.all(np.isfinite(value))
    assert np.allclose(value, value.T, atol=1e-19, rtol=1e-8)
    return value


def main() -> None:
    c = matrix(SOURCE / "C.csv")
    l = matrix(LSOURCE)
    d = np.zeros((10, 8))
    for offset, column in ((0, 0), (5, 4)):
        for turn in range(4):
            d[offset + turn, column + turn] = 0.5
            d[offset + turn + 1, column + turn] = 0.5
    cn = d @ c @ d.T
    radii = np.r_[np.full(4, 0.01125), np.full(4, 0.01325)]
    r = 2 * np.pi * radii / (5.8e7 * 0.0005 * 0.001)
    assert np.min(np.linalg.eigvalsh(c)) > 0 and np.min(np.linalg.eigvalsh(l)) > 0
    assert np.min(np.linalg.eigvalsh(cn)) >= -1e-22
    rng = np.random.default_rng(5516)
    u = rng.normal(size=10)
    assert np.isclose(u @ cn @ u, (d.T @ u) @ c @ (d.T @ u), rtol=1e-12)
    np.savetxt(HERE / "Cnode.csv", cn, delimiter=",", fmt="%.17e")
    np.savetxt(HERE / "L.csv", l, delimiter=",", fmt="%.17e")
    np.savetxt(HERE / "R.csv", r.reshape(-1, 1), delimiter=",", fmt="%.17e")
    summary = {"source_C": str(SOURCE / "C.csv"), "source_L": str(LSOURCE),
               "source_C_sha256": hashlib.sha256((SOURCE / "C.csv").read_bytes()).hexdigest(),
               "source_L_sha256": hashlib.sha256(LSOURCE.read_bytes()).hexdigest(),
               "Cnode_min_eigen_F": float(np.linalg.eigvalsh(cn).min()),
               "Cnode_positive_offdiagonals": int(np.count_nonzero(np.triu(cn, 1) > 1e-18)),
               "Cnode_max_positive_offdiag_F": float(np.triu(cn, 1).max()),
               "L_min_eigen_H": float(np.linalg.eigvalsh(l).min()),
               "energy_check": "passed"}
    (HERE / "matrix_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
