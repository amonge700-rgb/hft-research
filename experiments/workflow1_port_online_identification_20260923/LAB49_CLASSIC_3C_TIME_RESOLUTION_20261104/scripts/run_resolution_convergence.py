"""LAB49 estimator: 5 ns versus 2 ns convergence without reading capacitor truth."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

import lab41_core as core


LAB = Path(__file__).resolve().parents[1]
RAW = LAB / "raw"
METHODS = (
    "S2_physical", "S2_fixed26", "S4_pre_edge", "S4_edge_post",
    "S4_physical", "S4_fixed153", "M1_full", "M1_fixed160",
    "E5_full", "E5_fixed160",
)


def crossing_time(t: np.ndarray, fraction: np.ndarray, level: float) -> float:
    above = fraction >= level
    hits = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if not len(hits):
        return float("nan")
    j = int(hits[np.argmin(np.abs(t[hits] - np.median(t)))])
    f0, f1 = fraction[j - 1], fraction[j]
    if f1 == f0:
        return float(t[j])
    return float(t[j - 1] + (level - f0) * (t[j] - t[j - 1]) / (f1 - f0))


def refine_event(case: dict, event: dict) -> dict:
    data = case["data"]
    t = data[:, 0]
    dt = case["bg"]["sample_dt_s"]
    center = event["center_index"]
    signal = data[:, 1] if event["dominant_side"] == "primary" else data[:, 2]
    r100 = max(5, round(100e-9 / dt))
    r20 = max(2, round(20e-9 / dt))
    lo, hi = max(0, center - r100), min(len(t), center + r100 + 1)
    pre = float(np.median(signal[max(0, center - r100):max(1, center - r20)]))
    post = float(np.median(signal[min(len(t) - 1, center + r20):min(len(t), center + r100)]))
    denom = post - pre
    fraction = (signal[lo:hi] - pre) / denom
    local_t = t[lo:hi]
    t10 = crossing_time(local_t, fraction, 0.1)
    t50 = crossing_time(local_t, fraction, 0.5)
    t90 = crossing_time(local_t, fraction, 0.9)
    slope = np.abs(np.gradient(signal[lo:hi], local_t))
    t_slope = float(local_t[int(np.argmax(slope))])
    if not np.isfinite(t50):
        raise RuntimeError(f"t50 crossing not found for {case['name']} {event['type']}")
    updated = dict(event)
    updated.update({
        "coarse_center_us": event["center_us"],
        "t10_us": t10 * 1e6,
        "t50_us": t50 * 1e6,
        "t90_us": t90 * 1e6,
        "t10_90_ns": (t90 - t10) * 1e9,
        "max_slope_us": t_slope * 1e6,
        "max_slope_V_per_s": float(np.max(slope)),
        "center_us": t50 * 1e6,
        "center_index": core.nearest_index(t, t50),
        "level_before_V": pre,
        "level_after_V": post,
    })
    return updated


def detect_all(case: dict) -> list[dict]:
    events = []
    for start in (50e-6, 60e-6, 70e-6):
        events.extend(refine_event(case, e) for e in core.detect_events(case, start, start + 10e-6))
    return events


def event_in_cycle(events: list[dict], kind: str, lo_us: float, hi_us: float) -> dict:
    matches = [e for e in events if e["type"] == kind and lo_us <= e["t50_us"] < hi_us]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {kind} in [{lo_us},{hi_us}), got {len(matches)}")
    return matches[0]


def event_window(case: dict, event: dict) -> tuple[dict, dict[str, np.ndarray]]:
    start, stop = core.sample_bounds(event, case, -350e-9, 450e-9)
    window = core.build_window(case, start, stop)
    return window, core.masks_for_event(window, event)


def select_relative_times(window: dict, event: dict, rel_s: np.ndarray) -> np.ndarray:
    target = event["center_us"] * 1e-6 + rel_s
    selected = np.array([core.nearest_index(window["time"], x) for x in target], dtype=int)
    if len(np.unique(selected)) != len(selected):
        raise RuntimeError("fixed-budget target times collapsed to duplicate samples")
    return selected


def fit_rows(window: dict, points: np.ndarray, label: str) -> tuple[np.ndarray, dict, dict]:
    rows = np.r_[points, len(window["time"]) + points]
    caps, nuisance, diag = core.fit(window["A"][rows], window["B"][rows], window["y"][rows])
    diag["method"] = label
    diag["time_sample_count"] = int(len(points))
    return caps, diag, {"A": window["A"][rows], "B": window["B"][rows], "times": np.r_[window["time"][points], window["time"][points]]}


def fit_single_methods(case: dict, event: dict) -> tuple[dict, dict]:
    window, masks = event_window(case, event)
    rel_s2 = np.arange(-50, 76, 5, dtype=float) * 1e-9
    rel_s4 = np.r_[np.arange(-350, -74, 5), np.arange(-50, 76, 5), np.arange(100, 451, 5)].astype(float) * 1e-9
    point_sets = {
        "S2_physical": np.flatnonzero(masks["edge"]),
        "S2_fixed26": select_relative_times(window, event, rel_s2),
        "S4_pre_edge": np.flatnonzero(masks["pre"] | masks["edge"]),
        "S4_edge_post": np.flatnonzero(masks["edge"] | masks["post"]),
        "S4_physical": np.flatnonzero(masks["pre"] | masks["edge"] | masks["post"]),
        "S4_fixed153": select_relative_times(window, event, rel_s4),
    }
    fits, designs = {}, {}
    for label, points in point_sets.items():
        caps, diag, design = fit_rows(window, points, label)
        fits[label] = {"caps_pF": caps.tolist(), "diagnostics": diag}
        designs[label] = design
    return fits, designs


def fit_m1(case: dict, fixed_count: int | None) -> tuple[np.ndarray, dict, dict]:
    t = case["data"][:, 0]
    start = core.nearest_index(t, 60e-6)
    stop = core.nearest_index(t, 70e-6) + 1
    window = core.build_window(case, start, stop)
    points = np.arange(len(window["time"])) if fixed_count is None else np.unique(
        np.rint(np.linspace(0, len(window["time"]) - 1, fixed_count)).astype(int)
    )
    label = "M1_full" if fixed_count is None else f"M1_fixed{fixed_count}"
    caps, diag, design = fit_rows(window, points, label)
    diag.update({f"holdout_{k}": v for k, v in core.whole_cycle(case, 70e-6, 80e-6, caps).items()})
    return caps, diag, design


def fit_e5(case: dict, events: list[dict], fixed_count: int | None) -> tuple[np.ndarray, dict]:
    chosen = [e for e in events if 50 <= e["t50_us"] < 70 and core.has_full_window(e, case)]
    A, B, y, metadata = core.combine_event_windows({case["name"]: case}, chosen, fixed_count)
    caps, _, diag = core.fit(A, B, y)
    diag.update(metadata)
    diag["method"] = "E5_full" if fixed_count is None else f"E5_fixed{fixed_count}"
    diag.update({f"holdout_{k}": v for k, v in core.whole_cycle(case, 70e-6, 80e-6, caps).items()})
    return caps, diag


def fisher(design: dict, sigma: float, bandwidth: float) -> dict:
    A, B, times = design["A"], design["B"], design["times"]
    n = len(times) // 2
    one_t = times[:n]
    cov1 = sigma ** 2 * np.sinc(2 * bandwidth * (one_t[:, None] - one_t[None, :]))
    cov1 += np.eye(n) * sigma ** 2 * 1e-10
    cinv1 = np.linalg.pinv(cov1, rcond=1e-10)
    cinv = np.zeros((2 * n, 2 * n))
    cinv[:n, :n] = cinv1
    cinv[n:, n:] = cinv1
    faa = A.T @ cinv @ A
    fab = A.T @ cinv @ B
    fbb = B.T @ cinv @ B
    fm = faa - fab @ np.linalg.pinv(fbb) @ fab.T
    d = np.sqrt(np.maximum(np.diag(fm), 0))
    fn = np.divide(fm, np.outer(d, d), out=np.zeros_like(fm), where=np.outer(d, d) > 0)
    eig = np.linalg.eigvalsh(fn)
    cov_p = np.linalg.pinv(fm)
    sd = np.sqrt(np.maximum(np.diag(cov_p), 0))
    corr = np.divide(cov_p, np.outer(sd, sd), out=np.zeros_like(cov_p), where=np.outer(sd, sd) > 0)
    return {
        "normalized_fisher_eigenvalues": eig.tolist(),
        "normalized_fisher_condition": float(eig[-1] / eig[0]) if eig[0] > 0 else None,
        "crlb_std_pF": sd.tolist(),
        "crlb_parameter_correlation": corr.tolist(),
        "noise_covariance_model": "sigma^2*sinc(2*B*Delta_t), independent current channels",
    }


def continuous_noise(rng: np.random.Generator, count: int, dt: float, bandwidth: float, sigma: float) -> np.ndarray:
    noise = rng.normal(size=(count, 2))
    freq = np.fft.rfftfreq(count, dt)
    for ch in range(2):
        spectrum = np.fft.rfft(noise[:, ch])
        spectrum[freq > bandwidth] = 0
        trace = np.fft.irfft(spectrum, n=count)
        trace -= np.mean(trace)
        trace *= sigma / np.sqrt(np.mean(trace ** 2))
        noise[:, ch] = trace
    return noise


def estimates_for_case(case: dict, events: list[dict]) -> tuple[dict, dict]:
    event = event_in_cycle(events, "primary_rise", 60, 70)
    fits, designs = fit_single_methods(case, event)
    for count in (None, 160):
        caps, diag, design = fit_m1(case, count)
        label = "M1_full" if count is None else "M1_fixed160"
        fits[label] = {"caps_pF": caps.tolist(), "diagnostics": diag}
        designs[label] = design
    for count in (None, 160):
        caps, diag = fit_e5(case, events, count)
        label = "E5_full" if count is None else "E5_fixed160"
        fits[label] = {"caps_pF": caps.tolist(), "diagnostics": diag}
    holdout = event_in_cycle(events, "primary_rise", 70, 80)
    for result in fits.values():
        caps = np.asarray(result["caps_pF"])
        result["holdout_event"] = core.holdout_event_score(case, holdout, caps)
        result["holdout_cycle"] = core.whole_cycle(case, 70e-6, 80e-6, caps)
    return fits, designs


def spectrum_rows(case: dict, caps_by_method: dict) -> list[dict]:
    t = case["data"][:, 0]
    start, stop = core.nearest_index(t, 70e-6), core.nearest_index(t, 80e-6)
    window = core.build_window(case, start, stop)
    dt = case["bg"]["sample_dt_s"]
    pre = np.zeros(len(window["time"]), dtype=bool)
    pre[:max(4, round(50e-9 / dt))] = True
    rows = []
    volt = case["data"][start:stop, 1:4]
    vf = np.fft.rfft(volt, axis=0)
    freq = np.fft.rfftfreq(len(volt), dt)
    for method, caps in caps_by_method.items():
        state = core.pre_state(window, pre, caps)
        observed = np.column_stack([window["y_p"] - window["b_p"] * state, window["y_s"] - window["b_s"] * state])
        predicted = np.column_stack([window["a_p"] @ caps, window["a_s"] @ caps])
        of = np.fft.rfft(observed, axis=0)
        pf = np.fft.rfft(predicted, axis=0)
        for h in range(1, 41):
            j = int(np.argmin(np.abs(freq - h * 100_000)))
            err = pf[j] - of[j]
            phase = float(np.angle(np.vdot(of[j], pf[j])))
            omega = 2 * np.pi * freq[j]
            s_be = (1 - np.exp(-1j * omega * dt)) / dt
            rows.append({
                "dt_ns": dt * 1e9, "method": method, "harmonic": h, "frequency_Hz": freq[j],
                "input_voltage_fft_norm": float(np.linalg.norm(vf[j])),
                "observed_cap_current_fft_norm": float(np.linalg.norm(of[j])),
                "relative_complex_error": float(np.linalg.norm(err) / max(np.linalg.norm(of[j]), 1e-30)),
                "phase_error_rad": phase, "BE_operator_abs_per_s": abs(s_be), "BE_operator_phase_rad": np.angle(s_be),
            })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-trials", type=int, default=100)
    parser.add_argument("--noise-bandwidth-hz", type=float, default=20e6)
    parser.add_argument("--noise-rms-a", type=float, default=0.00025)
    args = parser.parse_args()
    cases = {
        name: core.load_case(name, RAW / f"ports_{name}.csv", RAW / f"background_{name}.json")
        for name in ("5ns", "2ns")
    }
    events = {name: detect_all(case) for name, case in cases.items()}
    clean, designs = {}, {}
    for name, case in cases.items():
        clean[name], designs[name] = estimates_for_case(case, events[name])
        for method in ("S2_fixed26", "S4_fixed153", "M1_fixed160"):
            clean[name][method]["fisher"] = fisher(designs[name][method], args.noise_rms_a, args.noise_bandwidth_hz)

    event_rows = []
    for name in ("5ns", "2ns"):
        event_rows.extend(events[name])
    write_csv(LAB / "EVENT_CATALOG.csv", event_rows)

    ref_dt = 1e-9
    ref_count = int(round(cases["2ns"]["data"][-1, 0] / ref_dt)) + 1
    trial_rows = []
    for seed in range(args.noise_trials):
        ref_noise = continuous_noise(np.random.default_rng(seed), ref_count, ref_dt, args.noise_bandwidth_hz, args.noise_rms_a)
        for name, case in cases.items():
            indices = np.rint(case["data"][:, 0] / ref_dt).astype(int)
            sampled = ref_noise[indices]
            noisy = core.add_current_noise(case, sampled)
            try:
                fits, _ = estimates_for_case(noisy, events[name])
                for method in METHODS:
                    result = fits[method]
                    row = {
                        "seed": seed, "case": name, "dt_ns": case["bg"]["sample_dt_s"] * 1e9,
                        "method": method, "status": "ok", "noise_ip_rms_A": np.sqrt(np.mean(sampled[:, 0] ** 2)),
                        "noise_is_rms_A": np.sqrt(np.mean(sampled[:, 1] ** 2)),
                        "Cp_pF": result["caps_pF"][0], "Cs_pF": result["caps_pF"][1], "Cps_pF": result["caps_pF"][2],
                        "rank": result["diagnostics"]["effective_rank_rtol_1e-3"],
                        "holdout_total_relative_error": result["holdout_cycle"]["total_current_relative_error"],
                        "holdout_cap_increment_relative_error": result["holdout_cycle"]["cap_increment_relative_error"],
                    }
                    trial_rows.append(row)
            except Exception as exc:
                for method in METHODS:
                    trial_rows.append({
                        "seed": seed, "case": name, "dt_ns": case["bg"]["sample_dt_s"] * 1e9,
                        "method": method, "status": f"failed:{type(exc).__name__}:{exc}",
                        "noise_ip_rms_A": np.sqrt(np.mean(sampled[:, 0] ** 2)), "noise_is_rms_A": np.sqrt(np.mean(sampled[:, 1] ** 2)),
                        "Cp_pF": "", "Cs_pF": "", "Cps_pF": "", "rank": "",
                        "holdout_total_relative_error": "", "holdout_cap_increment_relative_error": "",
                    })
    write_csv(LAB / "TRIAL_ESTIMATES.csv", trial_rows)

    spec = []
    for name, case in cases.items():
        selected = {m: np.asarray(clean[name][m]["caps_pF"]) for m in ("S4_physical", "M1_full", "E5_fixed160")}
        spec.extend(spectrum_rows(case, selected))
    write_csv(LAB / "SPECTRUM.csv", spec)

    output = {
        "configuration": vars(args),
        "clean_estimates": clean,
        "events_by_case": {k: len(v) for k, v in events.items()},
        "input_hashes": {p.name: core.sha256(p) for p in sorted(RAW.iterdir()) if p.is_file()},
        "runtime": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__},
    }
    (LAB / "ESTIMATES.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "experiment": LAB.name,
        "estimator_reads_truth": False,
        "command": "run_resolution_convergence.py --noise-trials 100 --noise-bandwidth-hz 20000000 --noise-rms-a 0.00025",
        "outputs": ["ESTIMATES.json", "EVENT_CATALOG.csv", "TRIAL_ESTIMATES.csv", "SPECTRUM.csv"],
        "input_hashes": output["input_hashes"],
    }
    (LAB / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "ok", "trials": args.noise_trials, "rows": len(trial_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

