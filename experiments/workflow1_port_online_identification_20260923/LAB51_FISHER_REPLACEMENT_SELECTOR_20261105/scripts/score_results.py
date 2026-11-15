"""LAB51 isolated scorer; capacitor truth exists only in this file."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
TRUTH = np.asarray([5.31, 215.59, 28.36])
METHODS = ("Fixed_E3", "All_E5", "Random_2", "Fisher_D", "CEPR")


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def main() -> None:
    with (LAB / "TRIAL_RESULTS.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    summary = {}
    for case in ("5ns", "2ns"):
        summary[case] = {}
        for method in METHODS:
            subset = [row for row in rows if row["case"] == case and row["method"] == method]
            caps = np.asarray([[float(row[name]) for name in ("Cp_pF", "Cs_pF", "Cps_pF")] for row in subset])
            max_parameter_error = np.max(np.abs(caps - TRUTH) / TRUTH, axis=1)
            cycle_error = np.asarray([float(row["holdout_cycle_cap_increment_relative_error"]) for row in subset])
            worst_event = np.asarray([float(row["holdout_worst_event_relative_error"]) for row in subset])
            summary[case][method] = {
                "row_count": len(subset),
                "independent_noise_seed_count": len({row["seed"] for row in subset}),
                "max_parameter_error_p50": percentile(max_parameter_error, 50),
                "max_parameter_error_p95": percentile(max_parameter_error, 95),
                "holdout_cycle_cap_increment_error_p50": percentile(cycle_error, 50),
                "holdout_cycle_cap_increment_error_p95": percentile(cycle_error, 95),
                "holdout_worst_event_error_p95": percentile(worst_event, 95),
                "rank3_fraction": float(np.mean([int(float(row["rank"])) == 3 for row in subset])),
                "selected_pair_counts": {
                    pair: sum(row["pair"] == pair for row in subset) for pair in sorted({row["pair"] for row in subset})
                },
            }

    gates = {}
    for case in ("5ns", "2ns"):
        cepr, fisher, all_e5 = summary[case]["CEPR"], summary[case]["Fisher_D"], summary[case]["All_E5"]
        gates[case] = {
            "cycle_p95_10pct_better_than_fisher": cepr["holdout_cycle_cap_increment_error_p95"] <= 0.9 * fisher["holdout_cycle_cap_increment_error_p95"],
            "parameter_p95_10pct_better_than_fisher": cepr["max_parameter_error_p95"] <= 0.9 * fisher["max_parameter_error_p95"],
            "cycle_not_over_10pct_worse_than_all_e5": cepr["holdout_cycle_cap_increment_error_p95"] <= 1.1 * all_e5["holdout_cycle_cap_increment_error_p95"],
            "parameter_not_over_10pct_worse_than_all_e5": cepr["max_parameter_error_p95"] <= 1.1 * all_e5["max_parameter_error_p95"],
            "rank3_all": cepr["rank3_fraction"] == 1.0,
        }
        gates[case]["pass"] = all(gates[case].values())
    result = {
        "truth_pF": TRUTH.tolist(), "summary": summary, "gates": gates,
        "replacement_gate_pass": all(gates[case]["pass"] for case in gates),
    }
    (LAB / "SCORED_RESULTS.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "ok", "replacement_gate_pass": result["replacement_gate_pass"], "gates": gates}, ensure_ascii=False))


if __name__ == "__main__":
    main()

