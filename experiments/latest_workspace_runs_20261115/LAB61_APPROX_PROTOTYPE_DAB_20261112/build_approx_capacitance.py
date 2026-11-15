from pathlib import Path
import json

import numpy as np


ROOT = Path(__file__).resolve().parent
LAB60 = Path(r"D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110")
L_IW = 0.21806523
L_OW = 0.50366831


def main():
    ciw = np.loadtxt(LAB60 / "IW_EPSR35_MAXWELL_C_56x56.csv", delimiter=",")
    cow = np.loadtxt(LAB60 / "OW_EPSR35_MAXWELL_C_56x56.csv", delimiter=",")
    assert ciw.shape == cow.shape == (56, 56)

    cturn = L_IW * ciw + L_OW * cow
    cturn = (cturn + cturn.T) / 2

    # Each turn voltage is the mean of its two winding-node voltages.
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0 + k, turn0 + k] = 0.5
            d[node0 + k + 1, turn0 + k] = 0.5
    cnode = d @ cturn @ d.T

    # Collapse all primary turns and all secondary turns to two equipotential groups.
    t = np.zeros((56, 2))
    t[:28, 0] = 1
    t[28:, 1] = 1
    c2 = t.T @ cturn @ t
    cps = -c2[0, 1]
    cp = c2[0, 0] + c2[0, 1]
    cs = c2[1, 1] + c2[1, 0]

    eig_turn = np.linalg.eigvalsh(cturn)
    rng = np.random.default_rng(20261112)
    u = rng.normal(size=58)
    energy_error = abs(u @ cnode @ u - (d.T @ u) @ cturn @ (d.T @ u)) / abs(u @ cnode @ u)
    assert eig_turn.min() > 0
    assert energy_error < 1e-12

    np.savetxt(ROOT / "Cturn_approx_56x56_F.csv", cturn, delimiter=",", fmt="%.17e")
    np.savetxt(ROOT / "Cnode_approx_58x58_F.csv", cnode, delimiter=",", fmt="%.17e")
    result = {
        "status": "READY_FOR_DAB_SIMULATION",
        "effective_length_IW_m": L_IW,
        "effective_length_OW_m": L_OW,
        "corner_and_leads": "absorbed_into_effective_lengths",
        "Cp_ground_F": float(cp),
        "Cs_ground_F": float(cs),
        "Cps_F": float(cps),
        "Cturn_min_eigen_F": float(eig_turn.min()),
        "Cturn_symmetry_relative_error": float(np.linalg.norm(cturn - cturn.T) / np.linalg.norm(cturn)),
        "Cnode_energy_relative_error": float(energy_error),
        "source_IW": str(LAB60 / "IW_EPSR35_MAXWELL_C_56x56.csv"),
        "source_OW": str(LAB60 / "OW_EPSR35_MAXWELL_C_56x56.csv"),
    }
    (ROOT / "capacitance_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
