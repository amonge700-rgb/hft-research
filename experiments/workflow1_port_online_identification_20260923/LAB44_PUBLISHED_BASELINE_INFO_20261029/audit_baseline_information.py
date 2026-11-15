"""Audit published CM/DM capacitor topology and frozen PWM information directions."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "LAB43_CM_POWER_CONDITION_20261028"
sys.path.insert(0, str(ROOT / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import T, basis, energy_coordinates, matrix_from_z  # noqa: E402


def spectrum(path):
    raw = np.loadtxt(path, delimiter=",")
    assert raw.shape == (16001, 9)
    dt = float(np.median(np.diff(raw[:, 0])))
    assert np.max(np.abs(np.diff(raw[:, 0]) - dt)) < 1e-12
    n = round(10e-6 / dt)
    assert n == 2000
    return dt, 1 / (n * dt), np.fft.rfft(raw[-n - 1:-1, 1:5], axis=0) / n


def energy_gradient(z):
    step = 1e-3  # pF, all six input coordinates have the same physical unit.
    columns = []
    for j in range(6):
        delta = np.zeros(6)
        delta[j] = step
        columns.append((energy_coordinates(matrix_from_z(z + delta))
                        - energy_coordinates(matrix_from_z(z - delta))) / (2 * step))
    jac = np.stack(columns, axis=1)
    assert jac.shape == (3, 6) and np.linalg.matrix_rank(jac) == 3
    return jac


def information(voltage, dt, f0, energy_j):
    matrices = 1e-12 * basis()  # A/pF.
    complex_j = np.asarray([
        np.stack([((1 - np.exp(-2j * np.pi * h * f0 * dt)) / dt) * b @ voltage[h]
                  for b in matrices], axis=-1)
        for h in range(1, 21)])
    j = np.r_[complex_j.real.reshape(-1, 6), complex_j.imag.reshape(-1, 6)]
    eigenvalues, vectors = np.linalg.eigh(j.T @ j)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[idx], vectors[:, idx]
    energy_basis = np.linalg.svd(energy_j, full_matrices=False)[2].T
    cos = np.linalg.svd(vectors[:, :3].T @ energy_basis, compute_uv=False)
    return {
        "singular_A_per_pF": np.sqrt(np.maximum(eigenvalues, 0)).tolist(),
        "condition_number": float(np.sqrt(eigenvalues[0] / eigenvalues[-1])),
        "energy_top3_principal_angles_deg": np.degrees(np.arccos(np.clip(cos, 0, 1))).tolist(),
        "top3_fraction_trace_F": float(sum(eigenvalues[:3]) / sum(eigenvalues)),
        "energy_coordinate_top3_fraction": [
            float(sum((vectors[:, :3].T @ row) ** 2) / sum(row ** 2))
            for row in energy_j],
    }


def main():
    archived = json.loads((SRC / "results_power2.json").read_text(encoding="utf-8"))
    z = np.array(archived["frozen_z_pF"])
    diagonal = np.array(archived["three_diagonal_z_pF"])
    assert np.all(diagonal[:3] > 0) and np.all(diagonal[3:] == 0)
    # Ostergaard et al. 2020 Fig. 4: C1 across A-B, C2 across C-D,
    # C12 between ideal half-winding midpoints; their midpoint voltage is T[2]v.
    paper = sum(diagonal[j] * np.outer(T[j], T[j]) for j in range(3))
    existing = sum(value * matrix for value, matrix in zip(diagonal, basis()))
    gap = float(np.max(np.abs(paper - existing)))
    assert gap < 1e-12
    paths = {
        "H0": ROOT / "LAB38_FOUR_CURRENT_DAB_20261026/closedloop_80us_5ns_four_current.csv",
        "H1": ROOT / "LAB40_CROSS_OPERATING_DAB_20261026/closedloop_80us_5ns_four_current_bus90.csv",
        "H2": ROOT / "LAB42_CM_PAPER_PLAN_AUDIT_20261028/closedloop_80us_5ns_four_current_bus110.csv",
        "H3": SRC / "closedloop_80us_5ns_four_current_power2.csv",
    }
    energy_j = energy_gradient(z)
    hashes, infos = {}, {}
    for condition, path in paths.items():
        dt, f0, voltage = spectrum(path)
        assert abs(f0 - 100e3) < 1
        hashes[condition] = hashlib.sha256(path.read_bytes()).hexdigest()
        infos[condition] = information(voltage, dt, f0, energy_j)
    assert hashes["H0"] == archived["source_data_sha256"]
    assert hashes["H3"] == archived["new_data_sha256"]
    report = {
        "doi": "10.1109/IECON43393.2020.9255142",
        "baseline": "Ostergaard et al. Fig. 4 symmetric C1/C2/C12 capacitive subnetwork only",
        "mapping_pF": dict(zip(["C1", "C2", "C12"], diagonal[:3].tolist())),
        "terminal_matrix_max_gap_pF": gap,
        "boundary": "Published capacitive topology, not the paper's offline extraction or ideal magnetic model; both predictors share the same numerical magnetic/ground background.",
        "information_protocol": "H0/H1/H2/H3 four-voltage spectra h1-20; four-current design; fixed background; equal per-channel noise; all six M coefficients in pF. H1-H3 information does not re-estimate parameters.",
        "energy_gradient": energy_j.tolist(),
        "waveform_sha256": hashes,
        "information": infos,
    }
    (HERE / "audit_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"mapping": report["mapping_pF"], "gap": gap,
                      "information": infos}, indent=2))


if __name__ == "__main__":
    main()
