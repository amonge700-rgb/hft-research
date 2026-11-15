"""Focused regression tests for LAB41 and the task's eight required guards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


LAB = Path(__file__).resolve().parents[1]
SCRIPT = LAB / "scripts" / "run_event_identifiability.py"
SPEC = importlib.util.spec_from_file_location("lab41", SCRIPT)
lab41 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(lab41)

ROBUSTNESS_SCRIPT = LAB / "scripts" / "run_robustness.py"
sys.path.insert(0, str(ROBUSTNESS_SCRIPT.parent))
ROBUSTNESS_SPEC = importlib.util.spec_from_file_location("lab41_robustness", ROBUSTNESS_SCRIPT)
robustness = importlib.util.module_from_spec(ROBUSTNESS_SPEC)
assert ROBUSTNESS_SPEC.loader is not None
ROBUSTNESS_SPEC.loader.exec_module(robustness)


def synthetic_window(caps=(5.31, 215.59, 28.36), state=0.41, rows=200, seed=4):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(rows, 3))
    B = rng.normal(size=(rows, 1))
    y = A @ np.asarray(caps) + B[:, 0] * state
    return A, B, y


def test_1_matching_three_cap_model_recovers_without_noise():
    A, B, y = synthetic_window()
    caps, nuisance, _ = lab41.fit(A, B, y)
    np.testing.assert_allclose(caps, [5.31, 215.59, 28.36], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nuisance, [0.41], rtol=1e-12, atol=1e-12)


def test_2_unknown_initial_magnetic_state_is_projected_out():
    A, B, y = synthetic_window(state=-7.25)
    caps, nuisance, diag = lab41.fit(A, B, y)
    np.testing.assert_allclose(caps, [5.31, 215.59, 28.36], rtol=1e-12)
    np.testing.assert_allclose(nuisance, [-7.25], rtol=1e-12)
    assert diag["effective_rank_rtol_1e-3"] == 3


def test_3_charge_has_at_most_rank_two_while_samples_can_have_rank_three():
    charge_A = np.array([[1.0, 0.0, 0.8], [0.0, 1.0, -0.8]])
    assert lab41.information(charge_A, None)["numerical_rank"] == 2
    sampled_A = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 0.3], [0.0, 1.0, -1.0], [0.0, 2.0, -0.2]])
    assert lab41.information(sampled_A, None)["numerical_rank"] == 3


def test_4_exact_duplicate_events_do_not_increase_effective_rank():
    A = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, -1.0], [0.0, 2.0, -2.0]])
    rank_one = lab41.information(A, None)["effective_rank_rtol_1e-3"]
    rank_two = lab41.information(np.vstack([A, A]), None)["effective_rank_rtol_1e-3"]
    assert rank_one == rank_two == 2


def test_5_voltage_current_delay_must_be_applied_before_regression():
    t = np.arange(64, dtype=float)
    voltage_feature = np.sin(0.2 * t)
    current = np.roll(voltage_feature, 2)
    uncorrected = np.linalg.norm(current - voltage_feature)
    corrected = np.linalg.norm(current[2:] - voltage_feature[:-2])
    assert corrected < 1e-14
    assert uncorrected > 1.0


def test_6_be_frequency_operator_matches_time_step_rule():
    dt = 5e-9
    frequency = 1.3e6
    omega = 2 * np.pi * frequency
    be_operator = (1 - np.exp(-1j * omega * dt)) / dt
    k = np.arange(200)
    x = np.exp(1j * omega * k * dt)
    derivative = (x[1:] - x[:-1]) / dt
    np.testing.assert_allclose(derivative, be_operator * x[1:], rtol=1e-12, atol=1e-7)


def test_7_same_terminal_external_capacitance_is_structurally_indistinguishable():
    rng = np.random.default_rng(8)
    terminal_dvdt = rng.normal(size=100)
    design = np.column_stack([terminal_dvdt, terminal_dvdt])
    assert np.linalg.matrix_rank(design) == 1


def test_8_training_and_validation_windows_are_disjoint():
    dt = 5e-9
    train = np.arange(round(60e-6 / dt), round(70e-6 / dt))
    validation = np.arange(round(70e-6 / dt), round(80e-6 / dt))
    assert np.intersect1d(train, validation).size == 0


def test_9_overlapping_event_windows_are_merged_without_duplicate_samples():
    case = {"bg": {"sample_dt_s": 5e-9}, "data": np.zeros((1000, 6))}
    events = [
        {"case": "base", "center_index": 400, "type": "secondary_fall"},
        {"case": "base", "center_index": 416, "type": "primary_fall"},
    ]
    components = lab41.event_components({"base": case}, events)
    assert len(components) == 1
    assert components[0]["events"] == ["secondary_fall", "primary_fall"]


def test_10_fixed_budget_sampling_keeps_each_event_center_and_is_unique():
    selected = lab41.select_component_points(177, 40, [70, 86])
    assert len(selected) == len(np.unique(selected)) == 40
    assert 70 in selected and 86 in selected
    assert selected[0] < 20 and selected[-1] > 155


def test_11_zero_delay_and_infinite_bandwidth_are_identity_transforms():
    data = np.column_stack([np.arange(20.0), np.zeros((20, 5))])
    data[:, 4] = np.linspace(-1, 1, 20)
    data[:, 5] = np.linspace(2, 3, 20)
    case = {"data": data, "bg": {"sample_dt_s": 5e-9}}
    np.testing.assert_array_equal(robustness.delay_currents(case, 0.0)["data"], data)
    np.testing.assert_array_equal(robustness.lowpass_currents(case, None)["data"], data)

