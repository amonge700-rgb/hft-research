"""LAB41 Gate B robustness runs. This estimator does not read capacitor truth."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run_event_identifiability as core


LAB = Path(__file__).resolve().parents[1]


def copy_case(case: dict) -> dict:
    return {**case, "data": case["data"].copy(), "bg": dict(case["bg"])}


def with_background_factor(case: dict, key: str, factor: float) -> dict:
    changed = copy_case(case)
    changed["bg"][key] *= factor
    return changed


def delay_currents(case: dict, delay_s: float) -> dict:
    changed = copy_case(case)
    if delay_s == 0:
        return changed
    t = changed["data"][:, 0]
    for column in (4, 5):
        signal = changed["data"][:, column].copy()
        changed["data"][:, column] = np.interp(t - delay_s, t, signal, left=signal[0], right=signal[-1])
    return changed


def lowpass_currents(case: dict, cutoff_hz: float | None) -> dict:
    changed = copy_case(case)
    if cutoff_hz is None:
        return changed
    dt = changed["bg"]["sample_dt_s"]
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    alpha = dt / (tau + dt)
    for column in (4, 5):
        raw = changed["data"][:, column].copy()
        filtered = np.empty_like(raw)
        filtered[0] = raw[0]
        for k in range(1, len(raw)):
            filtered[k] = filtered[k - 1] + alpha * (raw[k] - filtered[k - 1])
        changed["data"][:, column] = filtered
    return changed


def evaluate(case: dict, groups: dict[str, list[dict]]) -> dict[str, dict]:
    methods = {"M1_full_cycle": core.full_cycle_baseline(case, 60e-6, 70e-6, 80e-6)}
    for name, events in groups.items():
        A, B, y, metadata = core.combine_event_windows({"base": case}, events, 160)
        caps, _, diag = core.fit(A, B, y)
        diag.update(metadata)
        diag["holdout_cycle_70_80us"] = core.whole_cycle(case, 70e-6, 80e-6, caps)
        methods[name] = diag
    return methods


def main() -> None:
    base = core.load_case("base", core.SOURCE / "ports_5ns.csv", core.SOURCE / "background_5ns.json")
    base50 = core.detect_events(base, 50e-6, 60e-6)
    base60 = core.detect_events(base, 60e-6, 70e-6)
    groups = {
        "M5_E4_fixed160": sorted(base60, key=lambda event: event["center_us"]),
        "M5_E5_fixed160": sorted(base50 + base60, key=lambda event: event["center_us"]),
    }
    conditions: list[tuple[str, str, float | None, dict]] = []
    for percent in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        conditions.append(("leakage_L_error", "percent", percent,
                           with_background_factor(base, "leakage_L_H", 1.0 + percent / 100.0)))
    for percent in (-20.0, -5.0, 0.0, 5.0, 20.0):
        conditions.append(("leakage_R_error", "percent", percent,
                           with_background_factor(base, "leakage_R_Ohm", 1.0 + percent / 100.0)))
    for delay_ns in (0.0, 1.0, 2.0, 5.0, 10.0):
        conditions.append(("current_delay", "ns", delay_ns, delay_currents(base, delay_ns * 1e-9)))
    for cutoff_mhz in (None, 50.0, 20.0, 10.0, 5.0):
        label = None if cutoff_mhz is None else cutoff_mhz
        conditions.append(("current_bandwidth", "MHz", label,
                           lowpass_currents(base, None if cutoff_mhz is None else cutoff_mhz * 1e6)))

    rows = []
    for family, unit, value, case in conditions:
        for method, diag in evaluate(case, groups).items():
            holdout = diag.get("holdout_cycle_70_80us")
            if holdout is None:
                holdout = {
                    "total_current_relative_error": diag["holdout_total_relative_error"],
                    "cap_increment_relative_error": diag["holdout_cap_increment_relative_error"],
                }
            rows.append({
                "condition_family": family,
                "condition_value": "inf" if value is None else value,
                "condition_unit": unit,
                "method": method,
                "Cp": diag["estimate_pF"][0],
                "Cs": diag["estimate_pF"][1],
                "Cps": diag["estimate_pF"][2],
                "effective_rank": diag["effective_rank_rtol_1e-3"],
                "time_samples": diag["row_count"] // 2,
                "holdout_total_current_relative_error": holdout["total_current_relative_error"],
                "holdout_cap_increment_relative_error": holdout["cap_increment_relative_error"],
            })
    output = LAB / "ROBUSTNESS_ESTIMATES.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "command": "python scripts/run_robustness.py",
        "truth_used_by_estimator": False,
        "input_sha256": core.sha256(core.SOURCE / "ports_5ns.csv"),
        "background_sha256": core.sha256(core.SOURCE / "background_5ns.json"),
        "method_spec_sha256": core.sha256(LAB / "ROBUSTNESS_SPEC.md"),
        "runner_sha256": core.sha256(Path(__file__)),
        "core_estimator_sha256": core.sha256(Path(core.__file__)),
        "output_sha256": core.sha256(output),
        "numpy_version": np.__version__,
        "condition_rows": len(rows),
    }
    (LAB / "ROBUSTNESS_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
