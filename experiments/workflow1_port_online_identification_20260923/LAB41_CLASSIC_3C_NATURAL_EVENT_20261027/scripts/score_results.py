"""Score LAB41 estimates against truth kept outside the estimator."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[6]
TRUTH_PATH = WORKSPACE / "wf1_classic_3c_closedloop_20261022" / "truth.json"
CAP_NAMES = ("Cp", "Cs", "Cps")


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def score_caps(estimate: list[float], truth: np.ndarray) -> dict:
    estimate_array = np.asarray(estimate, dtype=float)
    signed = (estimate_array - truth) / truth * 100.0
    absolute = np.abs(signed)
    return {
        "estimate_pF": estimate_array.tolist(),
        "signed_error_percent": dict(zip(CAP_NAMES, signed.tolist())),
        "absolute_error_percent": dict(zip(CAP_NAMES, absolute.tolist())),
        "max_absolute_error_percent": float(np.max(absolute)),
    }


def flatten_noiseless(estimates: dict) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    for event_type, methods in estimates["single_event"].items():
        for method, diag in methods.items():
            rows.append((f"single/{event_type}/{method}", diag))
    for group, budgets in estimates["multi_event"].items():
        for budget, diag in budgets.items():
            rows.append((f"multi/{group}/{budget}", diag))
    rows.append(("baseline/M1_full_cycle", estimates["M1_full_cycle"]))
    return rows


def main() -> None:
    estimates = json.loads((LAB / "ESTIMATES.json").read_text(encoding="utf-8"))
    truth_json = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    truth = np.array([truth_json[f"{name}_pF"] for name in CAP_NAMES], dtype=float)

    noiseless: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for method, diag in flatten_noiseless(estimates):
        scored = score_caps(diag["estimate_pF"], truth)
        noiseless[method] = {
            **scored,
            "effective_rank": diag["effective_rank_rtol_1e-3"],
            "normalized_condition": diag["normalized_condition"],
            "normalized_singular": diag["normalized_singular"],
            "time_samples": diag["row_count"] // 2,
            "holdout_events": diag.get("holdout_events"),
            "holdout_cycle_70_80us": diag.get("holdout_cycle_70_80us"),
            "holdout_total_relative_error": diag.get("holdout_total_relative_error"),
            "holdout_cap_increment_relative_error": diag.get("holdout_cap_increment_relative_error"),
        }
        row = {
            "result_type": "noiseless",
            "method": method,
            "trials": 1,
            "effective_rank": diag["effective_rank_rtol_1e-3"],
            "time_samples": diag["row_count"] // 2,
            "max_abs_error_percent": scored["max_absolute_error_percent"],
        }
        for i, name in enumerate(CAP_NAMES):
            row[f"{name}_estimate_pF"] = scored["estimate_pF"][i]
            row[f"{name}_signed_error_percent"] = scored["signed_error_percent"][name]
            row[f"{name}_p95_abs_error_percent"] = ""
        csv_rows.append(row)

    grouped: dict[str, list[dict]] = defaultdict(list)
    with (LAB / "TRIAL_ESTIMATES.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[f"{row['family']}/{row['method']}"] .append(row)

    noise_summary: dict[str, dict] = {}
    for method, trials in sorted(grouped.items()):
        estimates_array = np.array([[float(row[name]) for name in CAP_NAMES] for row in trials])
        signed = (estimates_array - truth) / truth * 100.0
        absolute = np.abs(signed)
        summary = {
            "trials": len(trials),
            "median_estimate_pF": dict(zip(CAP_NAMES, np.median(estimates_array, axis=0).tolist())),
            "median_signed_error_percent": dict(zip(CAP_NAMES, np.median(signed, axis=0).tolist())),
            "median_absolute_error_percent": dict(zip(CAP_NAMES, np.median(absolute, axis=0).tolist())),
            "p95_absolute_error_percent": dict(zip(CAP_NAMES, np.percentile(absolute, 95, axis=0).tolist())),
            "p95_max_parameter_error_percent": percentile(np.max(absolute, axis=1).tolist(), 95),
            "effective_rank": int(trials[0]["effective_rank"]),
            "time_samples": int(trials[0]["time_samples"]),
        }
        noise_summary[method] = summary
        row = {
            "result_type": "noise_0.25mA",
            "method": method,
            "trials": len(trials),
            "effective_rank": summary["effective_rank"],
            "time_samples": summary["time_samples"],
            "max_abs_error_percent": summary["p95_max_parameter_error_percent"],
        }
        for name in CAP_NAMES:
            row[f"{name}_estimate_pF"] = summary["median_estimate_pF"][name]
            row[f"{name}_signed_error_percent"] = summary["median_signed_error_percent"][name]
            row[f"{name}_p95_abs_error_percent"] = summary["p95_absolute_error_percent"][name]
        csv_rows.append(row)

    with (LAB / "RESULTS.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    scored = {
        "truth_path": str(TRUTH_PATH),
        "truth_pF": dict(zip(CAP_NAMES, truth.tolist())),
        "truth_isolation": "truth read only by this scorer; estimator manifest records truth_used_by_estimator=false",
        "noiseless": noiseless,
        "noise_0.25mA_100_paired_trials": noise_summary,
    }
    (LAB / "SCORED_RESULTS.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
