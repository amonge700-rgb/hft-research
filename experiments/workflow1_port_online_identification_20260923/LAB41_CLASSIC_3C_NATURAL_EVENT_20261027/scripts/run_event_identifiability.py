"""LAB41 estimator: natural-edge and multi-event classic three-C identification.

This estimator never reads the capacitor truth. Scoring is a separate script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[6]
SOURCE = WORKSPACE / "wf1_classic_3c_closedloop_20261022"
CAP_NAMES = ("Cp", "Cs", "Cps")
NOISE_SIGMA_A = 0.00025


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_case(name: str, ports: Path, background: Path) -> dict:
    data = np.loadtxt(ports, delimiter=",")
    bg = json.loads(background.read_text(encoding="utf-8"))
    assert data.shape[1] == 6
    assert np.allclose(np.diff(data[:, 0]), bg["sample_dt_s"], atol=1e-14, rtol=1e-8)
    return {"name": name, "data": data, "bg": bg, "ports": ports, "background": background}


def nearest_index(t: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(t - value)))


def estimate_transition_time(t: np.ndarray, x: np.ndarray, center: int, dt: float) -> float:
    radius = max(4, round(100e-9 / dt))
    lo, hi = max(0, center - radius), min(len(x), center + radius + 1)
    pre = float(np.median(x[lo:max(lo + 1, center - 2)]))
    post = float(np.median(x[min(hi - 1, center + 3):hi]))
    if abs(post - pre) < 1e-12:
        return 0.0
    fraction = (x[lo:hi] - pre) / (post - pre)

    def crossing(level: float) -> float | None:
        indices = np.flatnonzero(fraction >= level)
        if not len(indices):
            return None
        j = int(indices[0])
        if j == 0:
            return float(t[lo])
        f0, f1 = fraction[j - 1], fraction[j]
        if f1 == f0:
            return float(t[lo + j])
        return float(t[lo + j - 1] + (level - f0) * (t[lo + j] - t[lo + j - 1]) / (f1 - f0))

    t10, t90 = crossing(0.1), crossing(0.9)
    return float(t90 - t10) if t10 is not None and t90 is not None else 0.0


def detect_events(case: dict, start: float, stop: float) -> list[dict]:
    data, bg = case["data"], case["bg"]
    t, vp, vs, vps, ip, is_ = data.T
    dt = bg["sample_dt_s"]
    lo = nearest_index(t, start)
    hi = nearest_index(t, stop)
    step = np.column_stack([np.diff(vp), np.diff(vs)])
    score = np.max(np.abs(step), axis=1)
    local = score[lo:hi]
    threshold = 0.05 * float(np.max(local))
    candidates = np.flatnonzero(local >= threshold) + lo + 1
    groups: list[list[int]] = []
    merge_samples = max(1, round(15e-9 / dt))
    for idx in candidates:
        if not groups or idx - groups[-1][-1] > merge_samples:
            groups.append([int(idx)])
        else:
            groups[-1].append(int(idx))

    events = []
    for group in groups:
        center = max(group, key=lambda k: score[k - 1])
        p_change = float(np.sum(np.diff(vp)[np.array(group) - 1]))
        s_change = float(np.sum(np.diff(vs)[np.array(group) - 1]))
        dominant = "primary" if abs(p_change) >= abs(s_change) else "secondary"
        large, small = sorted((abs(p_change), abs(s_change)), reverse=True)
        overlap = bool(large > 0 and small / large >= 0.25)
        signed = p_change if dominant == "primary" else s_change
        direction = "rise" if signed > 0 else "fall"
        label = "overlap_" + direction if overlap else dominant + "_" + direction
        level_radius = max(4, round(100e-9 / dt))
        p0 = max(0, center - level_radius)
        p1 = min(len(data), center + level_radius + 1)
        before = slice(p0, max(p0 + 1, center - 3))
        after = slice(min(p1 - 1, center + 3), p1)
        dv = np.median(data[after, 1:4], axis=0) - np.median(data[before, 1:4], axis=0)
        di = np.median(data[after, 4:6], axis=0) - np.median(data[before, 4:6], axis=0)
        signal = vp if dominant == "primary" else vs
        pre_start = max(0, center + round(-350e-9 / dt))
        pre_stop = max(pre_start + 1, center + round(-75e-9 / dt) + 1)
        edge_start = max(0, center + round(-50e-9 / dt))
        edge_stop = min(len(data), center + round(75e-9 / dt) + 1)
        post_start = max(0, center + round(100e-9 / dt))
        post_stop = min(len(data), center + round(450e-9 / dt) + 1)
        baseline_i = np.median(data[pre_start:pre_stop, 4:6], axis=0)
        edge_response = data[edge_start:edge_stop, 4:6] - baseline_i
        edge_rms = float(np.sqrt(np.mean(edge_response ** 2)))
        post = data[post_start:post_stop, 4:6]
        post_reference = np.median(post[-max(1, len(post) // 4):], axis=0) if len(post) else baseline_i
        post_residual = post - post_reference
        post_rms = float(np.sqrt(np.mean(post_residual ** 2))) if len(post) else float("nan")
        events.append({
            "case": case["name"],
            "cycle_start_us": start * 1e6,
            "cycle_stop_us": stop * 1e6,
            "event_start_us": float(t[group[0]] * 1e6),
            "event_end_us": float(t[group[-1]] * 1e6),
            "center_index": int(center),
            "center_us": float(t[center] * 1e6),
            "type": label,
            "dominant_side": dominant,
            "overlap": overlap,
            "delta_vp_V": float(dv[0]),
            "delta_vs_V": float(dv[1]),
            "delta_vps_V": float(dv[2]),
            "delta_ip_A": float(di[0]),
            "delta_is_A": float(di[1]),
            "rise_fall_10_90_ns": estimate_transition_time(t, signal, center, dt) * 1e9,
            "pre_state_time_samples": int(pre_stop - pre_start),
            "edge_time_samples": int(edge_stop - edge_start),
            "post_time_samples_available": int(post_stop - post_start),
            "joint_window_complete": bool(center + round(450e-9 / dt) + 1 <= len(data)),
            "edge_current_response_rms_A": edge_rms,
            "effective_current_snr_db_at_0p25mA": float(20 * np.log10(edge_rms / NOISE_SIGMA_A)),
            "post_current_residual_rms_A": post_rms,
            "detection_threshold_V_per_step": threshold,
        })
    return events


def sample_bounds(event: dict, case: dict, before_s: float, after_s: float, count: int | None = None) -> tuple[int, int]:
    center = event["center_index"]
    dt = case["bg"]["sample_dt_s"]
    if count is not None:
        start = center - count // 2
        return start, start + count
    start = center + round(before_s / dt)
    stop = center + round(after_s / dt) + 1
    return start, stop


def has_full_window(event: dict, case: dict, before_s: float = -350e-9, after_s: float = 450e-9) -> bool:
    start, stop = sample_bounds(event, case, before_s, after_s)
    return 0 <= start < stop <= len(case["data"])


def build_window(case: dict, start: int, stop: int) -> dict:
    data, bg = case["data"], case["bg"]
    assert 0 <= start < stop <= len(data)
    t, vp, vs, vps, ip, is_ = data.T
    dt = bg["sample_dt_s"]
    turns = bg["turn_ratio_primary_over_secondary"]
    l, r, g = bg["leakage_L_H"], bg["leakage_R_Ohm"], bg["leakage_parallel_G_S"]
    dvp = np.diff(vp, prepend=vp[0]) / dt * 1e-12
    dvs = np.diff(vs, prepend=vs[0]) / dt * 1e-12
    dvps = np.diff(vps, prepend=vps[0]) / dt * 1e-12
    indices = np.arange(start, stop)
    delta = vp[indices] - turns * vs[indices]
    alpha = l / (l + r * dt)
    beta = dt / (l + r * dt)
    forced = np.zeros(len(indices))
    initial = np.ones(len(indices))
    for k in range(1, len(indices)):
        forced[k] = alpha * forced[k - 1] + beta * delta[k]
        initial[k] = alpha * initial[k - 1]
    magnetic = forced + g * delta
    a_p = np.column_stack([dvp[indices], np.zeros(len(indices)), dvps[indices]])
    a_s = np.column_stack([np.zeros(len(indices)), dvs[indices], -dvps[indices]])
    b_p = initial[:, None]
    b_s = (-turns * initial)[:, None]
    y_p = ip[indices] - magnetic
    y_s = is_[indices] + turns * magnetic
    return {
        "indices": indices,
        "time": t[indices],
        "A": np.vstack([a_p, a_s]),
        "B": np.vstack([b_p, b_s]),
        "y": np.r_[y_p, y_s],
        "a_p": a_p,
        "a_s": a_s,
        "b_p": b_p[:, 0],
        "b_s": b_s[:, 0],
        "y_p": y_p,
        "y_s": y_s,
        "observed": np.r_[ip[indices], is_[indices]],
    }


def row_mask(point_mask: np.ndarray) -> np.ndarray:
    n = len(point_mask)
    return np.r_[np.flatnonzero(point_mask), n + np.flatnonzero(point_mask)]


def information(A: np.ndarray, B: np.ndarray | None) -> dict:
    effective = A.copy()
    if B is not None and B.size:
        q, _ = np.linalg.qr(B, mode="reduced")
        effective -= q @ (q.T @ effective)
    singular = np.linalg.svd(effective, compute_uv=False)
    norms = np.linalg.norm(effective, axis=0)
    normalized = np.zeros_like(effective)
    nonzero = norms > np.finfo(float).eps
    normalized[:, nonzero] = effective[:, nonzero] / norms[nonzero]
    normalized_singular = np.linalg.svd(normalized, compute_uv=False)
    largest = normalized_singular[0] if len(normalized_singular) else 0.0
    effective_rank = int(np.sum(normalized_singular >= largest * 1e-3)) if largest else 0
    condition = float(normalized_singular[0] / normalized_singular[-1]) if len(normalized_singular) and normalized_singular[-1] > 0 else None
    covariance = np.linalg.pinv(effective.T @ effective)
    scale = np.sqrt(np.maximum(np.diag(covariance), 0))
    denom = np.outer(scale, scale)
    corr = np.divide(covariance, denom, out=np.zeros_like(covariance), where=denom > 0)
    return {
        "singular_A_per_pF": singular.tolist(),
        "column_norm_A_per_pF": norms.tolist(),
        "normalized_singular": normalized_singular.tolist(),
        "numerical_rank": int(np.linalg.matrix_rank(effective)),
        "effective_rank_rtol_1e-3": effective_rank,
        "normalized_condition": condition,
        "parameter_correlation": corr.tolist(),
    }


def fit(A: np.ndarray, B: np.ndarray | None, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    design = A if B is None or not B.size else np.column_stack([A, B])
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    caps = solution[:3]
    nuisance = solution[3:]
    residual = design @ solution - y
    diag = information(A, B)
    diag.update({
        "estimate_pF": caps.tolist(),
        "nuisance_A": nuisance.tolist(),
        "row_count": int(len(y)),
        "fit_abs_error_A": float(np.linalg.norm(residual)),
        "fit_relative_error": float(np.linalg.norm(residual) / np.linalg.norm(y)),
    })
    return caps, nuisance, diag


def masks_for_event(window: dict, event: dict) -> dict[str, np.ndarray]:
    rel = window["time"] - event["center_us"] * 1e-6
    return {
        "pre": (rel >= -350e-9) & (rel <= -75e-9),
        "edge": (rel >= -50e-9) & (rel <= 75e-9),
        "post": (rel >= 100e-9) & (rel <= 450e-9),
        "score": (rel >= -50e-9) & (rel <= 450e-9),
    }


def pre_state(window: dict, mask: np.ndarray, caps: np.ndarray | None = None) -> float:
    rows = row_mask(mask)
    target = window["y"][rows].copy()
    if caps is not None:
        target -= window["A"][rows] @ caps
    b = window["B"][rows, 0]
    return float(b @ target / (b @ b))


def single_event_methods(case: dict, event: dict) -> dict:
    start, stop = sample_bounds(event, case, -350e-9, 450e-9)
    window = build_window(case, start, stop)
    masks = masks_for_event(window, event)
    state = pre_state(window, masks["pre"])
    edge_rows = row_mask(masks["edge"])

    # S1: two integrated charge equations after a pre-edge state estimate.
    dt = case["bg"]["sample_dt_s"]
    edge_points = np.flatnonzero(masks["edge"])
    charge_A = np.vstack([
        np.sum(window["a_p"][edge_points], axis=0) * dt,
        np.sum(window["a_s"][edge_points], axis=0) * dt,
    ])
    charge_y = np.array([
        np.sum(window["y_p"][edge_points] - window["b_p"][edge_points] * state) * dt,
        np.sum(window["y_s"][edge_points] - window["b_s"][edge_points] * state) * dt,
    ])
    s1_caps, _, s1 = fit(charge_A, None, charge_y)
    s1["pre_state_A"] = state

    # S2: edge samples only; one unknown magnetic state remains a nuisance.
    s2_caps, _, s2 = fit(window["A"][edge_rows], window["B"][edge_rows], window["y"][edge_rows])

    # S3: state fixed from pre-edge data, then only capacitors are fitted on the edge.
    s3_target = window["y"][edge_rows] - window["B"][edge_rows, 0] * state
    s3_caps, _, s3 = fit(window["A"][edge_rows], None, s3_target)
    s3["pre_state_A"] = state

    # S4: one consistent state and three capacitors over pre, edge, and post.
    use = masks["pre"] | masks["edge"] | masks["post"]
    s4_rows = row_mask(use)
    s4_caps, _, s4 = fit(window["A"][s4_rows], window["B"][s4_rows], window["y"][s4_rows])

    return {"S1_charge": s1, "S2_edge_samples": s2, "S3_prestate_edge": s3, "S4_pre_edge_post": s4}


def event_components(cases: dict[str, dict], events: list[dict]) -> list[dict]:
    """Merge overlapping windows from the same record to avoid duplicate evidence."""
    intervals = []
    for event in events:
        case = cases[event["case"]]
        start, stop = sample_bounds(event, case, -350e-9, 450e-9)
        intervals.append({
            "case": event["case"], "start": start, "stop": stop,
            "events": [event["type"]], "centers": [event["center_index"]],
        })
    intervals.sort(key=lambda item: (item["case"], item["start"]))
    components: list[dict] = []
    for interval in intervals:
        if components and interval["case"] == components[-1]["case"] and interval["start"] < components[-1]["stop"]:
            components[-1]["stop"] = max(components[-1]["stop"], interval["stop"])
            components[-1]["events"].extend(interval["events"])
            components[-1]["centers"].extend(interval["centers"])
        else:
            components.append(interval.copy())
    return components


def allocate_sample_counts(lengths: list[int], total: int) -> list[int]:
    assert total >= len(lengths) and total <= sum(lengths)
    ideal = np.asarray(lengths, dtype=float) * total / sum(lengths)
    counts = np.floor(ideal).astype(int)
    counts[counts == 0] = 1
    while int(np.sum(counts)) < total:
        candidates = np.flatnonzero(counts < np.asarray(lengths))
        index = int(candidates[np.argmax(ideal[candidates] - counts[candidates])])
        counts[index] += 1
    while int(np.sum(counts)) > total:
        candidates = np.flatnonzero(counts > 1)
        index = int(candidates[np.argmax(counts[candidates] - ideal[candidates])])
        counts[index] -= 1
    return counts.tolist()


def select_component_points(length: int, count: int, centers: list[int]) -> np.ndarray:
    """Keep edge samples while also covering pre/post state within a fixed budget."""
    if count == length:
        return np.arange(length)
    selected: set[int] = set()
    edge_target = max(len(centers), round(0.6 * count))
    offset = 0
    while len(selected) < edge_target:
        signed_offsets = (0,) if offset == 0 else (-offset, offset)
        for center in centers:
            for signed in signed_offsets:
                index = center + signed
                if 0 <= index < length:
                    selected.add(index)
                if len(selected) >= edge_target:
                    break
            if len(selected) >= edge_target:
                break
        offset += 1
    while len(selected) < count:
        chosen = np.asarray(sorted(selected), dtype=int)
        candidates = np.asarray([index for index in range(length) if index not in selected], dtype=int)
        distance = np.min(np.abs(candidates[:, None] - chosen[None, :]), axis=1)
        selected.add(int(candidates[np.argmax(distance)]))
    assert len(selected) == count
    return np.asarray(sorted(selected), dtype=int)


def combine_event_windows(cases: dict[str, dict], events: list[dict], count_total: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    components = event_components(cases, events)
    windows = [build_window(cases[item["case"]], item["start"], item["stop"]) for item in components]
    lengths = [len(window["time"]) for window in windows]
    counts = lengths if count_total is None else allocate_sample_counts(lengths, count_total)
    pieces = []
    for window, count, component in zip(windows, counts, components):
        n = len(window["time"])
        centers = [center - component["start"] for center in component["centers"]]
        selected = select_component_points(n, count, centers)
        rows = np.r_[selected, n + selected]
        pieces.append({"A": window["A"][rows], "B": window["B"][rows], "y": window["y"][rows]})
    A = np.vstack([piece["A"] for piece in pieces])
    y = np.concatenate([piece["y"] for piece in pieces])
    rows = sum(len(piece["y"]) for piece in pieces)
    B = np.zeros((rows, len(pieces)))
    offset = 0
    for column, piece in enumerate(pieces):
        n = len(piece["y"])
        B[offset:offset + n, column] = piece["B"][:, 0]
        offset += n
    metadata = {
        "raw_event_count": len(events),
        "nonoverlapping_window_components": len(components),
        "component_event_types": [item["events"] for item in components],
        "unique_available_time_samples": int(sum(lengths)),
    }
    return A, B, y, metadata


def holdout_event_score(case: dict, event: dict, caps: np.ndarray) -> dict:
    start, stop = sample_bounds(event, case, -350e-9, 450e-9)
    window = build_window(case, start, stop)
    masks = masks_for_event(window, event)
    state = pre_state(window, masks["pre"], caps)
    rows = row_mask(masks["score"])
    residual = window["A"][rows] @ caps + window["B"][rows, 0] * state - window["y"][rows]
    cap_observed = window["y"][rows] - window["B"][rows, 0] * state
    return {
        "event_type": event["type"],
        "center_us": event["center_us"],
        "state_from_pre_A": state,
        "cap_increment_relative_error": float(np.linalg.norm(residual) / np.linalg.norm(cap_observed)),
        "absolute_error_A": float(np.linalg.norm(residual)),
    }


def whole_cycle(case: dict, start_s: float, stop_s: float, caps: np.ndarray) -> dict:
    t = case["data"][:, 0]
    start, stop = nearest_index(t, start_s), nearest_index(t, stop_s)
    window = build_window(case, start, stop)
    pre_count = max(4, round(50e-9 / case["bg"]["sample_dt_s"]))
    pre_mask = np.zeros(len(window["time"]), dtype=bool)
    pre_mask[:pre_count] = True
    state = pre_state(window, pre_mask, caps)
    prediction_error = window["A"] @ caps + window["B"][:, 0] * state - window["y"]
    cap_observed = window["y"] - window["B"][:, 0] * state
    return {
        "state_from_first_50ns_A": state,
        "total_current_relative_error": float(np.linalg.norm(prediction_error) / np.linalg.norm(window["observed"])),
        "cap_increment_relative_error": float(np.linalg.norm(prediction_error) / np.linalg.norm(cap_observed)),
        "absolute_error_A": float(np.linalg.norm(prediction_error)),
    }


def full_cycle_baseline(case: dict, train_start: float, split: float, stop: float) -> dict:
    t = case["data"][:, 0]
    start, finish = nearest_index(t, train_start), nearest_index(t, stop) + 1
    window = build_window(case, start, finish)
    train_points = window["time"] < split
    test_points = window["time"] >= split
    train_rows, test_rows = row_mask(train_points), row_mask(test_points)
    caps, nuisance, diag = fit(window["A"][train_rows], window["B"][train_rows], window["y"][train_rows])
    residual = window["A"][test_rows] @ caps + window["B"][test_rows, 0] * nuisance[0] - window["y"][test_rows]
    cap_observed = window["y"][test_rows] - window["B"][test_rows, 0] * nuisance[0]
    diag["holdout_total_relative_error"] = float(np.linalg.norm(residual) / np.linalg.norm(window["observed"][test_rows]))
    diag["holdout_cap_increment_relative_error"] = float(np.linalg.norm(residual) / np.linalg.norm(cap_observed))
    return diag


def find_event(events: list[dict], event_type: str) -> dict:
    matches = [event for event in events if event["type"] == event_type]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {event_type}, got {len(matches)}")
    return matches[0]


def add_current_noise(case: dict, noise_pA: np.ndarray) -> dict:
    noisy = case["data"].copy()
    noisy[:, 4:6] += noise_pA
    return {**case, "data": noisy}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-trials", type=int, default=100)
    args = parser.parse_args()

    cases = {
        "base": load_case("base", SOURCE / "ports_5ns.csv", SOURCE / "background_5ns.json"),
        "bias2": load_case("bias2", SOURCE / "ports_bias2_5ns.csv", SOURCE / "background_bias2_5ns.json"),
    }
    cycles = [(50e-6, 60e-6), (60e-6, 70e-6), (70e-6, 80e-6)]
    catalogs = {name: {f"{a*1e6:.0f}_{b*1e6:.0f}": detect_events(case, a, b) for a, b in cycles}
                for name, case in cases.items()}
    catalog_rows = [event for by_cycle in catalogs.values() for events in by_cycle.values() for event in events]
    with (LAB / "EVENT_CATALOG.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog_rows[0]))
        writer.writeheader()
        writer.writerows(catalog_rows)

    base50, base60, base70 = (catalogs["base"][key] for key in ("50_60", "60_70", "70_80"))
    base70_valid = [event for event in base70 if has_full_window(event, cases["base"])]
    base70_excluded = [event for event in base70 if not has_full_window(event, cases["base"])]
    bias60 = catalogs["bias2"]["60_70"]
    primary60 = find_event(base60, "primary_rise")
    groups = {
        "E1_single_primary_rise": [primary60],
        "E2_repeated_primary_rise": [find_event(base50, "primary_rise"), primary60],
        "E3_primary_rise_secondary_fall": [primary60, find_event(base60, "secondary_fall")],
        "E4_all_events_one_cycle": sorted(base60, key=lambda x: x["center_us"]),
        "E5_all_events_two_cycles": sorted(base50 + base60, key=lambda x: x["center_us"]),
        "E6_base_plus_bias2": sorted(base60, key=lambda x: x["center_us"]) + sorted(bias60, key=lambda x: x["center_us"]),
    }

    single = {event["type"]: single_event_methods(cases["base"], event) for event in base60}
    multi = {}
    for group_name, events in groups.items():
        multi[group_name] = {}
        for budget_name, count in (("full_windows", None), ("fixed_160_samples", 160)):
            A, B, y, metadata = combine_event_windows(cases, events, count)
            caps, _, diag = fit(A, B, y)
            diag["event_types"] = [event["type"] for event in events]
            diag["time_sample_budget"] = int(len(y) // 2)
            diag.update(metadata)
            diag["holdout_events"] = [holdout_event_score(cases["base"], event, caps) for event in base70_valid]
            diag["holdout_events_excluded_for_incomplete_window"] = [
                {"event_type": event["type"], "center_us": event["center_us"]} for event in base70_excluded
            ]
            diag["holdout_cycle_70_80us"] = whole_cycle(cases["base"], 70e-6, 80e-6, caps)
            multi[group_name][budget_name] = diag

    baseline = full_cycle_baseline(cases["base"], 60e-6, 70e-6, 80e-6)
    output = {
        "scope": "archived T1 waveform reanalysis; estimator did not read truth",
        "single_event": single,
        "multi_event": multi,
        "M1_full_cycle": baseline,
    }
    (LAB / "ESTIMATES.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    trial_rows = []
    noise_sigma = NOISE_SIGMA_A
    for seed in range(args.noise_trials):
        rng = np.random.default_rng(seed)
        noisy_cases = {}
        for name, case in cases.items():
            noise = rng.normal(0.0, noise_sigma, size=(len(case["data"]), 2))
            noisy_cases[name] = add_current_noise(case, noise)
        methods = single_event_methods(noisy_cases["base"], primary60)
        for method, diag in methods.items():
            trial_rows.append({"seed": seed, "family": "single", "method": method,
                               **dict(zip(CAP_NAMES, diag["estimate_pF"])),
                               "effective_rank": diag["effective_rank_rtol_1e-3"],
                               "time_samples": diag["row_count"] // 2})
        for group_name, events in groups.items():
            for budget_name, count in (("full_windows", None), ("fixed_160_samples", 160)):
                A, B, y, _ = combine_event_windows(noisy_cases, events, count)
                _, _, diag = fit(A, B, y)
                trial_rows.append({"seed": seed, "family": "multi", "method": f"{group_name}/{budget_name}",
                                   **dict(zip(CAP_NAMES, diag["estimate_pF"])),
                                   "effective_rank": diag["effective_rank_rtol_1e-3"],
                                   "time_samples": diag["row_count"] // 2})
        diag = full_cycle_baseline(noisy_cases["base"], 60e-6, 70e-6, 80e-6)
        trial_rows.append({"seed": seed, "family": "baseline", "method": "M1_full_cycle",
                           **dict(zip(CAP_NAMES, diag["estimate_pF"])),
                           "effective_rank": diag["effective_rank_rtol_1e-3"],
                           "time_samples": diag["row_count"] // 2})
    with (LAB / "TRIAL_ESTIMATES.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trial_rows[0]))
        writer.writeheader()
        writer.writerows(trial_rows)

    repo = LAB.parents[2]
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    manifest = {
        "command": f"python scripts/run_event_identifiability.py --noise-trials {args.noise_trials}",
        "numpy_version": np.__version__,
        "git_branch": subprocess.run(["git", "-C", str(repo), "branch", "--show-current"], capture_output=True, text=True, check=True).stdout.strip(),
        "git_head": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "git_dirty": bool(status),
        "git_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "noise_sigma_A_per_sample": noise_sigma,
        "noise_seeds": list(range(args.noise_trials)),
        "estimator_sha256": sha256(Path(__file__)),
        "method_spec_sha256": sha256(LAB / "METHOD_SPEC.md"),
        "method_spec_amendment_sha256": sha256(LAB / "METHOD_SPEC_AMENDMENT_20261027.md"),
        "inputs": {str(path): sha256(path) for path in (
            SOURCE / "ports_5ns.csv", SOURCE / "background_5ns.json",
            SOURCE / "ports_bias2_5ns.csv", SOURCE / "background_bias2_5ns.json")},
        "outputs": ["EVENT_CATALOG.csv", "ESTIMATES.json", "TRIAL_ESTIMATES.csv"],
        "truth_used_by_estimator": False,
    }
    (LAB / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
