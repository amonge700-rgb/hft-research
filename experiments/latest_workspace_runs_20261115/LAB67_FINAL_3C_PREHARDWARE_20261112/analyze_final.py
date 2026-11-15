"""LAB67 final pre-hardware gate for classic three-capacitance recovery."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
WF = LAB.parent / "hft-worktrees" / "experiments" / "experiments" / "workflow1_port_online_identification_20260923"
sys.path.insert(0, str(WF / "LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104" / "scripts"))
import lab41_core as core  # noqa: E402

TRUTH = np.array([351.30574535813884, 21.62071270865254, 80.92171476439457])
SEEDS = 20
BUDGET = 160
DT_HI = 1e-9
DT_OUT = 5e-9
DECIMATION = 5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fractional_delay(x: np.ndarray, delay_s: float) -> np.ndarray:
    """Return y(t)=x(t-delay), with constant endpoint extension."""
    n = np.arange(len(x), dtype=float)
    shift = delay_s / DT_HI
    return np.interp(n - shift, n, x, left=x[0], right=x[-1])


def lowpass(x: np.ndarray, bandwidth_hz: float) -> np.ndarray:
    tau = 1.0 / (2.0 * np.pi * bandwidth_hz)
    a = float(np.exp(-DT_HI / tau))
    out = np.empty_like(x)
    out[0] = x[0]
    for k in range(1, len(x)):
        out[k] = a * out[k - 1] + (1.0 - a) * x[k]
    return out


def inverse_lowpass(y: np.ndarray, bandwidth_hz: float) -> np.ndarray:
    tau = 1.0 / (2.0 * np.pi * bandwidth_hz)
    a = float(np.exp(-DT_HI / tau))
    out = np.empty_like(y)
    out[0] = y[0]
    out[1:] = (y[1:] - a * y[:-1]) / (1.0 - a)
    return out


def common_antialias(x: np.ndarray) -> np.ndarray:
    # 101-tap, zero-phase, Hamming-windowed sinc; 40 MHz cutoff at 1 GHz input.
    taps = 101
    center = (taps - 1) / 2
    n = np.arange(taps) - center
    cutoff = 40e6 * DT_HI
    kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hamming(taps)
    kernel /= np.sum(kernel)
    pad = taps // 2
    out = np.empty_like(x)
    for column in range(x.shape[1]):
        padded = np.pad(x[:, column], pad, mode="reflect")
        out[:, column] = np.convolve(padded, kernel, mode="valid")
    return out


def chain_parameters(config_id: int) -> dict:
    # Frozen deterministic hardware-like channel conditions.
    rng = np.random.default_rng(6700 + config_id)
    return {
        "gain": rng.uniform(0.99, 1.01, size=2),
        "delay_s": rng.uniform(-8e-9, 8e-9, size=2),
        "bandwidth_hz": rng.uniform(10e6, 30e6, size=2),
    }


def prepare_case(raw: np.ndarray, meta: dict, scenario: str, seed: int) -> tuple[dict, dict]:
    assert raw.shape == (35001, 6)
    rng = np.random.default_rng(100000 * int(meta["config_id"]) + seed)
    signals = raw[:, 1:6].copy()
    calibration = {"scenario": scenario}

    if scenario == "clean":
        signals[:, 3:5] += rng.normal(0.0, 0.25e-3, size=(len(raw), 2))
    elif scenario == "calibrated_chain":
        params = chain_parameters(int(meta["config_id"]))
        corrected = np.empty((len(raw), 2))
        residuals = []
        for channel in range(2):
            gain = float(params["gain"][channel])
            delay = float(params["delay_s"][channel])
            bandwidth = float(params["bandwidth_hz"][channel])
            input_referred = signals[:, 3 + channel] + rng.normal(0.0, 0.25e-3, len(raw))
            measured = gain * lowpass(fractional_delay(input_referred, delay), bandwidth)

            # Independent calibration uncertainty, frozen before capacitor scoring.
            gain_est = gain * (1.0 + rng.normal(0.0, 2e-4))
            delay_est = delay + rng.normal(0.0, 0.03e-9)
            bandwidth_est = bandwidth * (1.0 + rng.normal(0.0, 0.01))
            restored = inverse_lowpass(measured / gain_est, bandwidth_est)
            restored = fractional_delay(restored, -delay_est)
            corrected[:, channel] = restored
            residuals.append({
                "gain_true": gain, "gain_est": gain_est,
                "delay_true_ns": delay * 1e9, "delay_est_ns": delay_est * 1e9,
                "bandwidth_true_MHz": bandwidth * 1e-6,
                "bandwidth_est_MHz": bandwidth_est * 1e-6,
            })
        signals[:, 3:5] = corrected
        calibration["channels"] = residuals
    else:
        raise ValueError(scenario)

    filtered = common_antialias(signals)
    derivative_raw = np.diff(signals[:, 0:3], axis=0, prepend=signals[0:1, 0:3]) / DT_HI * 1e-12
    derivative_hi = common_antialias(derivative_raw)
    delta_hi = signals[:, 0] - signals[:, 1]
    inductance = float(meta["requested_leakage_L_H"])
    resistance = 0.02
    alpha_hi = inductance / (inductance + resistance * DT_HI)
    beta_hi = DT_HI / (inductance + resistance * DT_HI)
    magnetic_hi = np.zeros(len(raw))
    for k in range(1, len(raw)):
        magnetic_hi[k] = alpha_hi * magnetic_hi[k - 1] + beta_hi * delta_hi[k]
    magnetic_hi += 1e-9 * delta_hi
    magnetic_hi = common_antialias(magnetic_hi[:, None])[:, 0]
    data = np.column_stack([raw[::DECIMATION, 0], filtered[::DECIMATION]])
    bg = {
        "sample_dt_s": DT_OUT,
        "turn_ratio_primary_over_secondary": 1.0,
        "leakage_L_H": float(meta["requested_leakage_L_H"]),
        "leakage_R_Ohm": 0.02,
        "leakage_parallel_G_S": 1e-9,
        "Fsw_Hz": float(meta["Fsw_Hz"]),
    }
    case = {"name": f"cfg{meta['config_id']}_{scenario}_{seed}", "data": data, "bg": bg,
            "derivative_pF": derivative_hi[::DECIMATION], "magnetic_A": magnetic_hi[::DECIMATION],
            "alpha_step": alpha_hi ** DECIMATION}
    return case, calibration


def build_window_ct(case: dict, start: int, stop: int) -> dict:
    data, bg = case["data"], case["bg"]
    t, vp, vs, vps, ip, is_ = data.T
    dt = float(bg["sample_dt_s"])
    turns = float(bg["turn_ratio_primary_over_secondary"])
    inductance = float(bg["leakage_L_H"])
    resistance = float(bg["leakage_R_Ohm"])
    conductance = float(bg["leakage_parallel_G_S"])
    if "derivative_pF" in case:
        dvp, dvs, dvps = case["derivative_pF"].T
    else:
        dvp = np.gradient(vp, dt, edge_order=2) * 1e-12
        dvs = np.gradient(vs, dt, edge_order=2) * 1e-12
        dvps = np.gradient(vps, dt, edge_order=2) * 1e-12
    indices = np.arange(start, stop)
    delta = vp[indices] - turns * vs[indices]
    alpha = float(case.get("alpha_step", (2.0 * inductance - resistance * dt) / (2.0 * inductance + resistance * dt)))
    initial = alpha ** np.arange(len(indices), dtype=float)
    if "magnetic_A" in case:
        magnetic = case["magnetic_A"][indices]
    else:
        beta = dt / (2.0 * inductance + resistance * dt)
        forced = np.zeros(len(indices))
        for k in range(1, len(indices)):
            forced[k] = alpha * forced[k - 1] + beta * (delta[k] + delta[k - 1])
        magnetic = forced + conductance * delta
    a_p = np.column_stack([dvp[indices], np.zeros(len(indices)), dvps[indices]])
    a_s = np.column_stack([np.zeros(len(indices)), dvs[indices], -dvps[indices]])
    b_p = initial[:, None]; b_s = (-turns * initial)[:, None]
    y_p = ip[indices] - magnetic; y_s = is_[indices] + turns * magnetic
    return {"indices": indices, "time": t[indices], "A": np.vstack([a_p, a_s]),
            "B": np.vstack([b_p, b_s]), "y": np.r_[y_p, y_s],
            "a_p": a_p, "a_s": a_s, "b_p": b_p[:, 0], "b_s": b_s[:, 0],
            "y_p": y_p, "y_s": y_s, "observed": np.r_[ip[indices], is_[indices]]}


def combine_ct(case: dict, events: list[dict], count_total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    components = core.event_components({case["name"]: case}, events)
    windows = [build_window_ct(case, item["start"], item["stop"]) for item in components]
    lengths = [len(window["time"]) for window in windows]
    counts = core.allocate_sample_counts(lengths, count_total)
    pieces = []
    for window, count, component in zip(windows, counts, components):
        centers = [center - component["start"] for center in component["centers"]]
        selected = core.select_component_points(len(window["time"]), count, centers)
        rows = np.r_[selected, len(window["time"]) + selected]
        pieces.append({"A": window["A"][rows], "B": window["B"][rows], "y": window["y"][rows]})
    A = np.vstack([piece["A"] for piece in pieces]); y = np.concatenate([piece["y"] for piece in pieces])
    B = np.zeros((len(y), len(pieces))); offset = 0
    for column, piece in enumerate(pieces):
        n = len(piece["y"]); B[offset:offset+n, column] = piece["B"][:, 0]; offset += n
    return A, B, y, {"raw_event_count": len(events), "nonoverlapping_window_components": len(components)}


def score_event_ct(case: dict, event: dict, caps: np.ndarray) -> dict:
    start, stop = core.sample_bounds(event, case, -350e-9, 450e-9)
    window = build_window_ct(case, start, stop)
    rel = window["time"] - event["center_us"] * 1e-6
    pre = (rel >= -350e-9) & (rel <= -75e-9)
    score = (rel >= -50e-9) & (rel <= 450e-9)
    pre_rows = core.row_mask(pre)
    target = window["y"][pre_rows] - window["A"][pre_rows] @ caps
    b = window["B"][pre_rows, 0]
    state = float(b @ target / (b @ b))
    rows = core.row_mask(score)
    residual = window["A"][rows] @ caps + window["B"][rows, 0] * state - window["y"][rows]
    cap_observed = window["y"][rows] - window["B"][rows, 0] * state
    return {"event_type": event["type"], "center_us": event["center_us"],
            "cap_increment_relative_error": float(np.linalg.norm(residual) / np.linalg.norm(cap_observed))}


def fit_case(case: dict) -> tuple[np.ndarray, dict, list[dict]]:
    train = [e for e in core.detect_events(case, 50e-6, 80e-6) if core.has_full_window(e, case)]
    assert len(train) >= 5, len(train)
    selected = sorted(train, key=lambda e: e["center_us"])[:5]
    A, B, y, metadata = combine_ct(case, selected, BUDGET)
    caps, _, diag = core.fit(A, B, y)
    diag.update(metadata)
    diag["train_event_types"] = [e["type"] for e in selected]
    return caps, diag, []


def score_independent_case(case: dict, caps: np.ndarray) -> list[dict]:
    events = [e for e in core.detect_events(case, 50e-6, 80e-6) if core.has_full_window(e, case)]
    assert len(events) >= 5
    return [score_event_ct(case, event, caps) for event in sorted(events, key=lambda e: e["center_us"])[:5]]


def quant(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    return {"median": float(np.median(x)), "p95": float(np.quantile(x, 0.95)), "max": float(np.max(x))}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    design = list(csv.DictReader((LAB / "DESIGN.csv").open(encoding="utf-8-sig")))
    trials: list[dict] = []
    calibration_records: list[dict] = []
    input_hashes = {}
    sources = []
    for row in design:
        cfg = int(row["config_id"])
        csv_path, json_path = LAB / f"config_{cfg:02d}.csv", LAB / f"config_{cfg:02d}.json"
        raw = np.loadtxt(csv_path, delimiter=",")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        input_hashes[str(csv_path)] = sha256(csv_path)
        sources.append((row, raw, meta))

    for scenario in ("clean", "calibrated_chain"):
        for seed in range(SEEDS):
            prepared = []
            for row, raw, meta in sources:
                case, calibration = prepare_case(raw, meta, scenario, seed)
                caps, diag, _ = fit_case(case)
                prepared.append((row, meta, case, caps, diag, calibration))
            for index, (row, meta, case, caps, diag, calibration) in enumerate(prepared):
                independent_case = prepared[(index + 1) % len(prepared)][2]
                holdout = score_independent_case(independent_case, caps)
                holdout_max = max(x["cap_increment_relative_error"] for x in holdout)
                rel = np.abs(caps - TRUTH) / TRUTH
                trials.append({
                    "config_id": int(meta["config_id"]), "split": row["split"], "scenario": scenario, "seed": seed,
                    "Cp_pF": caps[0], "Cs_pF": caps[1], "Cps_pF": caps[2],
                    "err_Cp": rel[0], "err_Cs": rel[1], "err_Cps": rel[2],
                    "max_cap_relative_error": float(np.max(rel)),
                    "holdout_event_relative_error_max": holdout_max,
                    "fit_relative_error": diag["fit_relative_error"],
                    "rank": diag["effective_rank_rtol_1e-3"],
                    "condition": diag["normalized_condition"],
                    "train_events": "|".join(diag["train_event_types"]),
                    "holdout_events": len(holdout),
                    "holdout_config_id": int(prepared[(index + 1) % len(prepared)][1]["config_id"]),
                })
                if scenario == "calibrated_chain":
                    calibration_records.append({"config_id": int(meta["config_id"]), "seed": seed, **calibration})
            print(f"LAB67_ANALYZE scenario={scenario} seed={seed:02d}", flush=True)

    write_csv(LAB / "TRIAL_RESULTS.csv", trials)
    summary = {"truth_pF": TRUTH.tolist(), "seeds_per_config": SEEDS, "budget": BUDGET, "input_sha256": input_hashes}
    gates = {}
    for scenario in ("clean", "calibrated_chain"):
        group = [x for x in trials if x["scenario"] == scenario]
        gates[scenario] = {
            "max_cap_relative_error": quant([x["max_cap_relative_error"] for x in group]),
            "holdout_event_relative_error_max": quant([x["holdout_event_relative_error_max"] for x in group]),
            "rank_min": min(x["rank"] for x in group),
            "condition": quant([x["condition"] for x in group]),
            "cases": len(group),
        }
    gates["clean"]["pass"] = gates["clean"]["rank_min"] == 3 and gates["clean"]["max_cap_relative_error"]["p95"] <= 0.01
    gates["calibrated_chain"]["pass"] = (
        gates["calibrated_chain"]["rank_min"] == 3
        and gates["calibrated_chain"]["max_cap_relative_error"]["p95"] <= 0.05
        and gates["calibrated_chain"]["max_cap_relative_error"]["max"] <= 0.10
        and gates["calibrated_chain"]["holdout_event_relative_error_max"]["p95"] <= 0.05
    )
    summary["gates"] = gates
    summary["all_pre_hardware_gates_pass"] = bool(gates["clean"]["pass"] and gates["calibrated_chain"]["pass"])
    (LAB / "RESULTS.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (LAB / "CALIBRATION_RECORDS.json").write_text(json.dumps(calibration_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "ok", "all_pre_hardware_gates_pass": summary["all_pre_hardware_gates_pass"]}))


if __name__ == "__main__":
    main()
