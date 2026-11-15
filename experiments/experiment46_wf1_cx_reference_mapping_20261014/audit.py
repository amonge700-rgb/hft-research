"""Check ideal grouped-electrode readings against EXP-045 C matrices."""

import csv
import json
import math
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "experiment45_comsol_teacher_validation_20261013" / "results"
CASES = (
    "open_baseline",
    "P2_z_minus",
    "P2_z_plus",
    "S2_r_minus",
    "S2_r_plus",
    "reference_gap_minus",
    "reference_gap_plus",
)
NAMES = ("P1", "P2", "P3", "P4", "S1", "S2", "S3", "S4")
P, S = range(4), range(4, 8)


def read_c(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == ("node", *NAMES), path
    assert tuple(row[0] for row in rows[1:]) == NAMES, path
    return [[float(value) for value in row[1:]] for row in rows[1:]]


def charge(c, electrodes, voltages):
    return math.fsum(
        math.fsum(c[i][j] * voltages[j] for j in range(8)) for i in electrodes
    )


def main():
    results = []
    for label in CASES:
        path = SOURCE / f"{label}_dense2p5" / "C.csv"
        c = read_c(path)
        scale = max(abs(value) for row in c for value in row)
        symmetry = max(abs(c[i][j] - c[j][i]) for i in range(8) for j in range(8))
        assert symmetry / scale < 1e-10, (label, "non-reciprocal C")
        assert all(c[i][j] <= 1e-24 for i in range(8) for j in range(8) if i != j), label

        # The reference is the implicit ninth conductor; row sums are its branches.
        row_sum = [math.fsum(row) for row in c]
        assert min(row_sum) >= -1e-18, (label, "negative reference branch")
        cx = -math.fsum(c[i][j] for i in P for j in S)
        cp_g = math.fsum(row_sum[i] for i in P)
        cs_g = math.fsum(row_sum[i] for i in S)
        assert cx > 0 and cp_g > 0 and cs_g > 0, label

        # P=1 V, S=0 V, reference=0 V: receiver charge isolates Cx.
        v = [1.0] * 4 + [0.0] * 4
        receiver = -charge(c, S, v)
        drive = charge(c, P, v)
        assert abs(receiver - cx) / cx < 1e-10, (label, "receiver mapping")
        assert abs(drive - cx - cp_g) / cx < 1e-10, (label, "drive mapping")
        floating = cx + cp_g * cs_g / (cp_g + cs_g)

        results.append(
            {
                "device": label,
                "cx_pF": cx * 1e12,
                "receiver_pF": receiver * 1e12,
                "primary_to_reference_pF": cp_g * 1e12,
                "secondary_to_reference_pF": cs_g * 1e12,
                "drive_input_grounded_pF": drive * 1e12,
                "drive_input_floating_reference_pF": floating * 1e12,
                "grounded_input_bias_percent": 100 * (drive / cx - 1),
                "floating_input_bias_percent": 100 * (floating / cx - 1),
                "receiver_relative_residual": abs(receiver - cx) / cx,
                "symmetry_relative_residual": symmetry / scale,
            }
        )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
