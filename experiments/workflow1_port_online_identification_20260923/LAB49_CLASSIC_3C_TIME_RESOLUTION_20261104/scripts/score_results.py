"""LAB49 isolated scorer. This is the only script that contains capacitor truth."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
TRUTH = {"Cp": 5.31, "Cs": 215.59, "Cps": 28.36}
CAPS = tuple(TRUTH)


def main() -> None:
    estimates = json.loads((LAB / "ESTIMATES.json").read_text(encoding="utf-8"))["clean_estimates"]
    clean_rows = []
    methods = list(estimates["5ns"])
    for method in methods:
        p5 = np.asarray(estimates["5ns"][method]["caps_pF"], dtype=float)
        p2 = np.asarray(estimates["2ns"][method]["caps_pF"], dtype=float)
        cross = np.abs(p2 - p5) / np.maximum(np.abs(p2), 1e-30) * 100
        for case, p in (("5ns", p5), ("2ns", p2)):
            truth = np.asarray(list(TRUTH.values()))
            err = np.abs(p - truth) / truth * 100
            diag = estimates[case][method]["diagnostics"]
            hc = estimates[case][method]["holdout_cycle"]
            clean_rows.append({
                "case": case, "method": method, "Cp_pF": p[0], "Cs_pF": p[1], "Cps_pF": p[2],
                "Cp_error_pct": err[0], "Cs_error_pct": err[1], "Cps_error_pct": err[2],
                "max_error_pct": np.max(err), "rank": diag["effective_rank_rtol_1e-3"],
                "normalized_condition": diag["normalized_condition"],
                "holdout_total_relative_error": hc["total_current_relative_error"],
                "holdout_cap_increment_relative_error": hc["cap_increment_relative_error"],
                "cross_dt_Cp_pct": cross[0], "cross_dt_Cs_pct": cross[1], "cross_dt_Cps_pct": cross[2],
                "cross_dt_max_pct": np.max(cross),
            })
    with (LAB / "RESULTS.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clean_rows[0]))
        writer.writeheader(); writer.writerows(clean_rows)

    with (LAB / "TRIAL_ESTIMATES.csv").open(encoding="utf-8-sig") as stream:
        trials = list(csv.DictReader(stream))
    mc = {}
    truth = np.asarray(list(TRUTH.values()))
    for method in methods:
        mc[method] = {}
        for case in ("5ns", "2ns"):
            subset = [r for r in trials if r["method"] == method and r["case"] == case]
            ok = [r for r in subset if r["status"] == "ok"]
            values = np.asarray([[float(r[f"{c}_pF"]) for c in CAPS] for r in ok]) if ok else np.empty((0, 3))
            rel = np.abs(values - truth) / truth * 100 if len(values) else np.empty((0, 3))
            mc[method][case] = {
                "attempted": len(subset), "succeeded": len(ok), "failed": len(subset) - len(ok),
                "rank3_count": sum(int(float(r["rank"])) == 3 for r in ok),
                "parameter_error_pct_p50": np.percentile(rel, 50, axis=0).tolist() if len(rel) else None,
                "parameter_error_pct_p95": np.percentile(rel, 95, axis=0).tolist() if len(rel) else None,
                "max_parameter_error_pct_p95": float(np.percentile(np.max(rel, axis=1), 95)) if len(rel) else None,
                "estimate_mean_pF": np.mean(values, axis=0).tolist() if len(values) else None,
                "estimate_std_pF": np.std(values, axis=0, ddof=1).tolist() if len(values) > 1 else None,
            }
    gates = {}
    for method in methods:
        rows = [r for r in clean_rows if r["method"] == method]
        rank_gate = bool(all(r["rank"] == 3 for r in rows))
        parameter_gate = bool(rows[0]["cross_dt_max_pct"] < 1)
        noise_values = [mc[method][c]["max_parameter_error_pct_p95"] for c in ("5ns", "2ns")]
        ratio = max(noise_values) / max(min(noise_values), 1e-30) if all(v is not None for v in noise_values) else None
        noise_gate = bool(ratio is not None and ratio < 10 and all(mc[method][c]["failed"] == 0 for c in ("5ns", "2ns")))
        gates[method] = {"rank_same_and_three": rank_gate, "cross_dt_parameter_lt_1pct": parameter_gate,
                         "noise_p95_no_order_flip": noise_gate, "noise_p95_ratio": ratio,
                         "overall_pre_gate": bool(rank_gate and parameter_gate and noise_gate)}
    scored = {"truth_pF": TRUTH, "monte_carlo": mc, "gates": gates}
    (LAB / "SCORED_RESULTS.json").write_text(json.dumps(scored, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "ok", "methods": len(methods), "gates_passed": sum(v["overall_pre_gate"] for v in gates.values())}))


if __name__ == "__main__":
    main()

