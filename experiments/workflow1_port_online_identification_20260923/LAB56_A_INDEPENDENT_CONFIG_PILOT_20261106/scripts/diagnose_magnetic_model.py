"""Read-only diagnostic: test whether LAB56 used the requested leakage L."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
CORE = LAB.parent / "LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104" / "scripts"
sys.path.insert(0, str(CORE))
import lab41_core as core  # noqa: E402

from analyze_pilot import fit_unique  # noqa: E402


def main() -> None:
    design = list(csv.DictReader((LAB / "DESIGN.csv").open(encoding="utf-8-sig")))
    grid_uH = np.linspace(25.0, 45.0, 81)
    rows = []
    for row in design:
        cfg = int(row["config_id"])
        raw = np.loadtxt(LAB / f"pilot_{cfg:02d}.csv", delimiter=",")
        requested = float(row["leakage_L_uH"])
        truth = np.asarray([float(row[k]) for k in ("Cp_pF", "Cs_pF", "Cps_pF")])
        base_bg = {
            "sample_dt_s": 5e-9,
            "turn_ratio_primary_over_secondary": float(row["N"]),
            "leakage_L_H": requested * 1e-6,
            "leakage_R_Ohm": float(row["R_Ohm"]),
            "leakage_parallel_G_S": 1e-9,
            "Fsw_Hz": float(row["Fsw_Hz"]),
        }
        base = {"name": f"pilot_{cfg:02d}", "data": raw, "bg": base_bg}
        events = [e for e in core.detect_events(base, raw[0, 0], raw[-1, 0]) if core.has_full_window(e, base)][:5]
        candidates = sorted(set(grid_uH.tolist() + [requested, 35.0]))
        fits = []
        for candidate in candidates:
            case = {**base, "bg": {**base_bg, "leakage_L_H": candidate * 1e-6}}
            caps, diag, _ = fit_unique(case, events, 160)
            cap_error = float(np.max(np.abs(caps - truth) / truth))
            fits.append((candidate, cap_error, float(diag["fit_relative_error"]), caps))
        by_truth = min(fits, key=lambda x: x[1])
        by_residual = min(fits, key=lambda x: x[2])
        requested_fit = min(fits, key=lambda x: abs(x[0] - requested))
        fixed_fit = min(fits, key=lambda x: abs(x[0] - 35.0))
        out = {
            "config_id": cfg,
            "split": row["split"],
            "requested_L_uH": requested,
            "truth_best_L_uH": by_truth[0],
            "residual_best_L_uH": by_residual[0],
            "requested_max_cap_error": requested_fit[1],
            "fixed35_max_cap_error": fixed_fit[1],
            "truth_best_max_cap_error": by_truth[1],
            "requested_fit_relative_error": requested_fit[2],
            "fixed35_fit_relative_error": fixed_fit[2],
            "residual_best_fit_relative_error": by_residual[2],
        }
        rows.append(out)
        print(
            f"LAB56_L_DIAG cfg={cfg:02d} requested={requested:.3f} "
            f"truth_best={by_truth[0]:.3f} residual_best={by_residual[0]:.3f} "
            f"err_req={requested_fit[1]*100:.3f}% err_35={fixed_fit[1]*100:.3f}%",
            flush=True,
        )
    with (LAB / "MODEL_MISMATCH_DIAGNOSTIC.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "purpose": "diagnostic only; truth is used to localize model mismatch, not for deployment",
        "median_abs_truth_best_minus_requested_uH": float(np.median([abs(r["truth_best_L_uH"] - r["requested_L_uH"]) for r in rows])),
        "median_abs_truth_best_minus_35_uH": float(np.median([abs(r["truth_best_L_uH"] - 35.0) for r in rows])),
        "median_requested_cap_error": float(np.median([r["requested_max_cap_error"] for r in rows])),
        "median_fixed35_cap_error": float(np.median([r["fixed35_max_cap_error"] for r in rows])),
        "rows": rows,
    }
    (LAB / "MODEL_MISMATCH_DIAGNOSTIC.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
