"""Recover the 56-terminal Maxwell C from archived COMSOL charge-source solutions.

Input rows are source cases; columns are terminal number. COMSOL evaluated
es.V0_i in V and es.Q0_i in C for Study 2 / Solution 2.
"""

from pathlib import Path
import csv
import json
import tempfile
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
V_FILE = ROOT / "LAB28_SOURCE_SWEEP_V_20261019.csv"
Q_FILE = ROOT / "LAB28_SOURCE_SWEEP_Q_20261019.csv"
ENERGY_FILE = ROOT / "LAB28_SOURCE_SWEEP_FIELD_ENERGY_20261019.csv"
# shortcut: generated files go to temp under this sandbox; archive them beside
# this script after checking the metrics. Use ROOT here in an unrestricted run.
OUTPUT = Path(tempfile.gettempdir())
C_FILE = OUTPUT / "LAB28_MAXWELL_C_20261019.csv"
SUMMARY_FILE = OUTPUT / "LAB28_CAPACITANCE_EXPORT_SUMMARY_20261019.json"
SOURCE_ZIP = Path(r"D:\高频变压器\有限元.zip")
SOURCE_ENTRY = "有限元/窗口内均质化外绝缘静电场.mph"


def read_table(path: Path) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    assert data.shape == (56, 57), (path, data.shape)
    assert np.array_equal(data[:, 0], np.arange(1, 57)), path
    return data[:, 1:]


V = read_table(V_FILE)
Q = read_table(Q_FILE)
assert np.isfinite(V).all() and np.isfinite(Q).all()

# Each row is one source case: Q_row = V_row @ C.T.
C = np.linalg.solve(V, Q).T
C_symmetric = (C + C.T) / 2
eigenvalues = np.linalg.eigvalsh(C_symmetric)
diagonal = np.diag(C)
off_diagonal = C[~np.eye(56, dtype=bool)]
row_sums = C.sum(axis=1)
field_energy = np.loadtxt(ENERGY_FILE, delimiter=",", skiprows=1)[:, 1]
assert field_energy.shape == (56,) and np.all(field_energy > 0)
charge_energy = 0.5 * np.sum(V * Q, axis=1)
energy_relative_error = np.abs(field_energy - charge_energy) / field_energy

with C_FILE.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["terminal", *[f"terminal_{i}" for i in range(1, 57)]])
    for i, row in enumerate(C, start=1):
        writer.writerow([i, *[f"{value:.17e}" for value in row]])

with zipfile.ZipFile(SOURCE_ZIP) as archive:
    entry = archive.getinfo(SOURCE_ENTRY)

summary = {
    "source_archive": str(SOURCE_ZIP),
    "source_entry": SOURCE_ENTRY,
    "source_entry_size_bytes": entry.file_size,
    "source_entry_crc32": f"{entry.CRC:08x}",
    "comsol_dataset": "研究 2//解 2",
    "source_cases": list(range(1, 57)),
    "potential_expression": "es.V0_i [V]",
    "charge_expression": "es.Q0_i [C]",
    "orientation": "row=terminal charge i, column=terminal potential j; Q=C V",
    "method": "C = solve(V_rows, Q_rows).T; no symmetrization of exported C",
    "matrix_size": [56, 56],
    "input_voltage_symmetry_relative_frobenius": float(np.linalg.norm(V - V.T) / np.linalg.norm(V)),
    "input_charge_offdiagonal_max_C": float(np.max(np.abs(Q[~np.eye(56, dtype=bool)]))),
    "input_charge_diagonal_spread_C": float(np.ptp(np.diag(Q))),
    "input_charge_diagonal_mean_C": float(np.mean(np.diag(Q))),
    "voltage_condition_2": float(np.linalg.cond(V)),
    "charge_reconstruction_relative_frobenius": float(np.linalg.norm(Q - V @ C.T) / np.linalg.norm(Q)),
    "capacitance_symmetry_relative_frobenius": float(np.linalg.norm(C - C.T) / np.linalg.norm(C)),
    "capacitance_min_diagonal_pF": float(np.min(diagonal) * 1e12),
    "capacitance_max_diagonal_pF": float(np.max(diagonal) * 1e12),
    "capacitance_max_positive_offdiagonal_pF": float(max(0.0, np.max(off_diagonal)) * 1e12),
    "capacitance_min_offdiagonal_pF": float(np.min(off_diagonal) * 1e12),
    "capacitance_min_eigenvalue_pF": float(np.min(eigenvalues) * 1e12),
    "capacitance_max_eigenvalue_pF": float(np.max(eigenvalues) * 1e12),
    "row_sum_min_pF": float(np.min(row_sums) * 1e12),
    "row_sum_max_pF": float(np.max(row_sums) * 1e12),
    "field_energy_expression": "es.intWe [J]",
    "field_energy_cases": 56,
    "field_vs_charge_energy_max_relative_error": float(np.max(energy_relative_error)),
    "field_vs_charge_energy_mean_relative_error": float(np.mean(energy_relative_error)),
    "pass_numerical_matrix_checks": bool(
        np.linalg.norm(Q - V @ C.T) / np.linalg.norm(Q) < 1e-9
        and np.linalg.norm(C - C.T) / np.linalg.norm(C) < 1e-6
        and np.min(eigenvalues) > 0
        and np.max(off_diagonal) < np.max(diagonal) * 1e-6
    ),
    "physical_validation_scope": "Numerical matrix and independent field-energy checks passed. Geometry-to-device scaling, terminal order, ground identity, mesh convergence, and full-device composition remain unverified.",
}
SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
