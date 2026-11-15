"""LAB51: compare Fisher-D with truth-free cross-event predictive-risk selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
WF1 = LAB.parent
LAB49 = WF1 / "LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"
sys.path.insert(0, str(LAB49 / "scripts"))

import lab41_core as core  # noqa: E402
import run_resolution_convergence as lab49  # noqa: E402


EVENT_TYPES = ("primary_rise", "primary_fall", "secondary_rise", "secondary_fall")
PAIRS = tuple(itertools.combinations(EVENT_TYPES, 2))
FIXED_PAIR = ("primary_rise", "secondary_fall")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cycles(events: list[dict]) -> dict[int, list[dict]]:
    return {start: [event for event in events if start <= event["t50_us"] < start + 10] for start in (50, 60, 70)}


def select_types(events: list[dict], event_types: tuple[str, ...]) -> list[dict]:
    chosen = [event for event in events if event["type"] in event_types]
    cycle_count = len({int(event["t50_us"] // 10) for event in events}) or 1
    assert len(chosen) == len(event_types) * cycle_count, (event_types, len(chosen), cycle_count)
    return sorted(chosen, key=lambda event: event["t50_us"])


def fit_events(case: dict, events: list[dict], budget: int) -> tuple[np.ndarray, dict]:
    A, B, y, metadata = core.combine_event_windows({case["name"]: case}, events, budget)
    caps, _, diagnostics = core.fit(A, B, y)
    diagnostics.update(metadata)
    diagnostics["time_sample_budget"] = budget
    return caps, diagnostics


def projected_design(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]


def fisher_pair(case: dict, development_events: list[dict], budget: int) -> tuple[tuple[str, str], list[dict]]:
    all_A, all_B, _, _ = core.combine_event_windows({case["name"]: case}, development_events, budget)
    scales = np.linalg.norm(projected_design(all_A, all_B), axis=0)
    assert np.all(scales > 0)
    rows = []
    for pair in PAIRS:
        A, B, _, _ = core.combine_event_windows(
            {case["name"]: case}, select_types(development_events, pair), budget
        )
        design = projected_design(A, B) / scales
        eigenvalues = np.linalg.eigvalsh(design.T @ design)
        score = float(np.sum(np.log(np.maximum(eigenvalues, 1e-15))))
        rows.append({"pair": list(pair), "logdet": score, "eigenvalues": eigenvalues.tolist()})
    winner = tuple(max(rows, key=lambda row: row["logdet"])["pair"])
    return winner, rows


def event_risk(case: dict, validation_events: list[dict], caps: np.ndarray) -> tuple[float, float, list[dict]]:
    scores = [core.holdout_event_score(case, event, caps) for event in validation_events]
    relative = np.asarray([score["cap_increment_relative_error"] for score in scores])
    absolute = np.asarray([score["absolute_error_A"] for score in scores])
    observed_norm = absolute / np.maximum(relative, 1e-30)
    aggregate = float(np.linalg.norm(absolute) / max(np.linalg.norm(observed_norm), 1e-30))
    return float(np.max(relative)), aggregate, scores


def cepr_pair(case: dict, by_cycle: dict[int, list[dict]], budget: int) -> tuple[tuple[str, str], list[dict]]:
    assert budget % 2 == 0
    rows = []
    for pair in PAIRS:
        fold_scores = []
        for train_start, valid_start in ((50, 60), (60, 50)):
            caps, _ = fit_events(case, select_types(by_cycle[train_start], pair), budget // 2)
            worst, aggregate, _ = event_risk(case, by_cycle[valid_start], caps)
            fold_scores.append((worst, aggregate))
        worst = max(score[0] for score in fold_scores)
        aggregate = float(np.sqrt(np.mean(np.square([score[1] for score in fold_scores]))))
        rows.append({"pair": list(pair), "worst_event_risk": worst, "aggregate_risk": aggregate})
    winner = tuple(min(rows, key=lambda row: (row["worst_event_risk"], row["aggregate_risk"]))["pair"])
    return winner, rows


def evaluate_method(case: dict, development_events: list[dict], holdout_events: list[dict],
                    pair: tuple[str, ...], budget: int, method: str) -> dict:
    caps, diagnostics = fit_events(case, select_types(development_events, pair), budget)
    worst, aggregate, event_scores = event_risk(case, holdout_events, caps)
    return {
        "method": method,
        "pair": list(pair),
        "caps_pF": caps.tolist(),
        "diagnostics": diagnostics,
        "holdout_worst_event_relative_error": worst,
        "holdout_aggregate_event_relative_error": aggregate,
        "holdout_events": event_scores,
        "holdout_cycle": core.whole_cycle(case, 70e-6, 80e-6, caps),
    }


def evaluate_case(case: dict, clean_events: list[dict], budget: int) -> tuple[dict, dict]:
    by_cycle = cycles(clean_events)
    development = by_cycle[50] + by_cycle[60]
    holdout = [event for event in by_cycle[70] if core.has_full_window(event, case)]
    assert {event["type"] for event in holdout} == set(EVENT_TYPES) - {"secondary_rise"}
    fisher_winner, fisher_table = fisher_pair(case, development, budget)
    cepr_winner, cepr_table = cepr_pair(case, by_cycle, budget)
    methods = {
        "Fixed_E3": evaluate_method(case, development, holdout, FIXED_PAIR, budget, "Fixed_E3"),
        "All_E5": evaluate_method(case, development, holdout, EVENT_TYPES, budget, "All_E5"),
        "Fisher_D": evaluate_method(case, development, holdout, fisher_winner, budget, "Fisher_D"),
        "CEPR": evaluate_method(case, development, holdout, cepr_winner, budget, "CEPR"),
    }
    random_rows = [evaluate_method(case, development, holdout, pair, budget, "Random_2") for pair in PAIRS]
    selection = {
        "fisher_pair": list(fisher_winner), "cepr_pair": list(cepr_winner),
        "fisher_candidates": fisher_table, "cepr_candidates": cepr_table,
    }
    return {"methods": methods, "random_pairs": random_rows}, selection


def trial_row(seed: int, case_name: str, result: dict) -> dict:
    caps = result["caps_pF"]
    return {
        "seed": seed, "case": case_name, "method": result["method"], "pair": "+".join(result["pair"]),
        "Cp_pF": caps[0], "Cs_pF": caps[1], "Cps_pF": caps[2],
        "rank": result["diagnostics"]["effective_rank_rtol_1e-3"],
        "holdout_worst_event_relative_error": result["holdout_worst_event_relative_error"],
        "holdout_aggregate_event_relative_error": result["holdout_aggregate_event_relative_error"],
        "holdout_cycle_total_relative_error": result["holdout_cycle"]["total_current_relative_error"],
        "holdout_cycle_cap_increment_relative_error": result["holdout_cycle"]["cap_increment_relative_error"],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-trials", type=int, default=100)
    parser.add_argument("--budget", type=int, default=160)
    parser.add_argument("--noise-bandwidth-hz", type=float, default=20e6)
    parser.add_argument("--noise-rms-a", type=float, default=0.00025)
    args = parser.parse_args()
    assert args.budget >= 16 and args.budget % 2 == 0

    raw = LAB49 / "raw"
    cases = {
        name: core.load_case(name, raw / f"ports_{name}.csv", raw / f"background_{name}.json")
        for name in ("5ns", "2ns")
    }
    detected = {name: lab49.detect_all(case) for name, case in cases.items()}
    clean, selections = {}, {}
    for name, case in cases.items():
        clean[name], selections[name] = evaluate_case(case, detected[name], args.budget)

    ref_dt = 1e-9
    ref_count = int(round(cases["2ns"]["data"][-1, 0] / ref_dt)) + 1
    trial_rows = []
    for seed in range(args.noise_trials):
        noise = lab49.continuous_noise(
            np.random.default_rng(seed), ref_count, ref_dt, args.noise_bandwidth_hz, args.noise_rms_a
        )
        for name, case in cases.items():
            indices = np.rint(case["data"][:, 0] / ref_dt).astype(int)
            noisy_case = core.add_current_noise(case, noise[indices])
            evaluated, _ = evaluate_case(noisy_case, detected[name], args.budget)
            for result in evaluated["methods"].values():
                trial_rows.append(trial_row(seed, name, result))
            for result in evaluated["random_pairs"]:
                trial_rows.append(trial_row(seed, name, result))

    write_csv(LAB / "TRIAL_RESULTS.csv", trial_rows)
    input_files = [raw / f"{stem}_{name}.{suffix}" for name in ("5ns", "2ns")
                   for stem, suffix in (("ports", "csv"), ("background", "json"))]
    output = {
        "configuration": vars(args), "clean": clean, "selection": selections,
        "input_hashes": {str(path.relative_to(LAB49)): sha256(path) for path in input_files},
        "truth_used_by_estimator": False,
        "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
    }
    (LAB / "ESTIMATES.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    repo = WF1.parents[1]
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    manifest = {
        "experiment": LAB.name,
        "command": f"python scripts/run_selector_benchmark.py --noise-trials {args.noise_trials} --budget {args.budget}",
        "git_branch": subprocess.run(["git", "-C", str(repo), "branch", "--show-current"], capture_output=True, text=True, check=True).stdout.strip(),
        "git_head": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "git_dirty": bool(status), "git_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "inputs": output["input_hashes"], "truth_used_by_estimator": False,
        "run_outputs": ["ESTIMATES.json", "TRIAL_RESULTS.csv"],
        "post_run_outputs": ["SCORED_RESULTS.json", "REPORT.md"],
    }
    (LAB / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "ok", "trials": args.noise_trials, "rows": len(trial_rows), "selection": selections}, ensure_ascii=False))


if __name__ == "__main__":
    main()

