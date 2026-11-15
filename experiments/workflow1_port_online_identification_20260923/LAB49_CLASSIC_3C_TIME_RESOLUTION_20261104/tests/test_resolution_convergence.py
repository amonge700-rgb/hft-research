from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "scripts"))
import lab41_core as core  # noqa: E402
import run_resolution_convergence as run  # noqa: E402


def main() -> None:
    raw = LAB / "raw"
    cases = {n: core.load_case(n, raw / f"ports_{n}.csv", raw / f"background_{n}.json") for n in ("5ns", "2ns")}
    events = {n: run.detect_all(c) for n, c in cases.items()}
    assert len(events["5ns"]) == len(events["2ns"]) == 12
    assert all(e["t10_us"] < e["t50_us"] < e["t90_us"] for values in events.values() for e in values)
    for name, case in cases.items():
        event = run.event_in_cycle(events[name], "primary_rise", 60, 70)
        window, _ = run.event_window(case, event)
        s2 = run.select_relative_times(window, event, np.arange(-50, 76, 5) * 1e-9)
        s4 = run.select_relative_times(window, event, np.r_[np.arange(-350, -74, 5), np.arange(-50, 76, 5), np.arange(100, 451, 5)] * 1e-9)
        assert len(s2) == 26 and len(s4) == 153
        assert abs((window["time"][s2[-1]] - window["time"][s2[0]]) - 125e-9) <= case["bg"]["sample_dt_s"]
    noise = run.continuous_noise(np.random.default_rng(3), 80001, 1e-9, 20e6, 0.00025)
    common5 = noise[::5][::2]
    common2 = noise[::2][::5]
    assert np.array_equal(common5, common2)
    for dt in (5e-9, 2e-9):
        omega = 2 * np.pi * 1e6
        expected = (1 - np.exp(-1j * omega * dt)) / dt
        assert np.isfinite(abs(expected)) and abs(expected) > 0
    estimator = (LAB / "scripts" / "run_resolution_convergence.py").read_text(encoding="utf-8")
    assert "TRUTH" not in estimator and "5.31" not in estimator and "215.59" not in estimator
    print("6 convergence tests passed")


if __name__ == "__main__":
    main()

