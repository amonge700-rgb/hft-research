"""Recover and validate the OW 56-terminal Maxwell capacitance matrix."""

from pathlib import Path
import csv
import json

import numpy as np


LAB = Path(__file__).resolve().parent
WF = LAB.parent
V = np.loadtxt(LAB / "OW_source_sweep_terminal_voltage_V.csv", delimiter=",")
Q = np.loadtxt(LAB / "OW_source_sweep_terminal_charge_C.csv", delimiter=",")
W = np.loadtxt(LAB / "OW_source_sweep_field_energy_J.csv", delimiter=",")
assert V.shape == (56, 56), V.shape
assert Q.shape == (56, 56), Q.shape
assert W.shape == (56,), W.shape
assert np.isfinite(V).all() and np.isfinite(Q).all() and np.isfinite(W).all()

# Each source case is a row: Q_row = V_row @ C.T.
C = np.linalg.solve(V, Q).T
Cs = (C + C.T) / 2
eig = np.linalg.eigvalsh(Cs)
diag = np.diag(C)
off_mask = ~np.eye(56, dtype=bool)
off = C[off_mask]
row_sum = C.sum(axis=1)
q_energy = 0.5 * np.sum(V * Q, axis=1)
energy_rel = np.abs(W - q_energy) / np.maximum(np.abs(W), np.finfo(float).tiny)
q_reconstruction = np.linalg.norm(Q - V @ C.T) / np.linalg.norm(Q)
symmetry = np.linalg.norm(C - C.T) / np.linalg.norm(C)


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["terminal", *[f"terminal_{i}" for i in range(1, 57)]])
        for i, row in enumerate(matrix, 1):
            writer.writerow([i, *[f"{x:.17e}" for x in row]])


ow_path = LAB / "OW_MAXWELL_C_56x56.csv"
write_matrix(ow_path, C)

# A labeled diagnostic candidate only. It is not promoted as full-device truth
# unless node/reference/scaling equivalence and external validation are shown.
iw_raw = np.loadtxt(WF / "LAB28_MAXWELL_C_20261019.csv", delimiter=",", skiprows=1)
assert iw_raw.shape == (56, 57)
assert np.array_equal(iw_raw[:, 0], np.arange(1, 57))
C_iw = iw_raw[:, 1:]
C_sum = C_iw + C
sum_eig = np.linalg.eigvalsh((C_sum + C_sum.T) / 2)
sum_path = LAB / "IW_PLUS_OW_NAIVE_SUM_CANDIDATE_56x56.csv"
write_matrix(sum_path, C_sum)

summary = {
    "status": "completed",
    "matrix_size": [56, 56],
    "source_model": "OW_56turn_charge_sweep_corrected.mph",
    "study": "std2 / StationarySourceSweep",
    "physics": {"mf_active": False, "es_active": True, "term1_type": "Charge"},
    "method": "C = solve(V_rows, Q_rows).T; exported matrix is not symmetrized",
    "orientation": "row=terminal charge i; column=terminal voltage j; Q=C V",
    "input_voltage_condition_2": float(np.linalg.cond(V)),
    "input_charge_offdiagonal_max_abs_C": float(np.max(np.abs(Q[off_mask]))),
    "input_charge_diagonal_mean_C": float(np.mean(np.diag(Q))),
    "input_charge_diagonal_spread_C": float(np.ptp(np.diag(Q))),
    "charge_reconstruction_relative_frobenius": float(q_reconstruction),
    "capacitance_symmetry_relative_frobenius": float(symmetry),
    "capacitance_min_diagonal_pF": float(np.min(diag) * 1e12),
    "capacitance_max_diagonal_pF": float(np.max(diag) * 1e12),
    "capacitance_min_offdiagonal_pF": float(np.min(off) * 1e12),
    "capacitance_max_positive_offdiagonal_pF": float(max(0.0, np.max(off)) * 1e12),
    "capacitance_min_eigenvalue_pF": float(np.min(eig) * 1e12),
    "capacitance_max_eigenvalue_pF": float(np.max(eig) * 1e12),
    "row_sum_min_pF": float(np.min(row_sum) * 1e12),
    "row_sum_max_pF": float(np.max(row_sum) * 1e12),
    "field_vs_charge_energy_max_relative_error": float(np.max(energy_rel)),
    "field_vs_charge_energy_mean_relative_error": float(np.mean(energy_rel)),
    "pass_numerical_matrix_checks": bool(
        q_reconstruction < 1e-9
        and symmetry < 1e-6
        and np.min(eig) > 0
        and np.max(off) < np.max(diag) * 1e-6
        and np.max(energy_rel) < 1e-6
    ),
    "naive_iw_plus_ow_candidate": {
        "file": sum_path.name,
        "min_eigenvalue_pF": float(np.min(sum_eig) * 1e12),
        "symmetry_relative_frobenius": float(np.linalg.norm(C_sum - C_sum.T) / np.linalg.norm(C_sum)),
        "status": "diagnostic_only_not_full_device_truth",
        "reason": "Ground entity sets and geometry domains differ; device-level composition/scaling has not yet been validated.",
    },
}
(LAB / "OW_CAPACITANCE_VALIDATION_SUMMARY.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
