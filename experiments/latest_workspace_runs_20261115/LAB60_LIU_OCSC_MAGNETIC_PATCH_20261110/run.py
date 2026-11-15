"""Liu-style offline open/short numerical check on the archived 56-turn network.

The primary is driven differentially at 1 V; the secondary is either fully
floating (open) or its terminals are tied together and floating (short).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
WF = OUT.parent / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import T, basis, modal_h, port_y  # noqa: E402

FREQ = np.arange(1, 21) * 100_000.0
VP = np.array([0.5, -0.5])
ONES = np.ones(2)


def input_current(y4: np.ndarray, termination: str) -> complex:
    ypp, yps, ysp, yss = y4[:2, :2], y4[:2, 2:], y4[2:, :2], y4[2:, 2:]
    if termination == "open":
        vs = -np.linalg.pinv(yss, rcond=1e-12) @ ysp @ VP
        residual = ysp @ VP + yss @ vs
        assert np.linalg.norm(residual) < 1e-6 * max(1.0, np.linalg.norm(ysp @ VP))
    else:
        den = ONES @ yss @ ONES
        num = ONES @ ysp @ VP
        u = -num / den if abs(den) > 1e-12 * np.linalg.norm(yss) else 0.0
        vs = u * ONES
        residual = ONES @ (ysp @ VP + yss @ vs)
        assert abs(residual) < 1e-6 * max(1.0, abs(num))
    ip = ypp @ VP + yps @ vs
    return complex(VP @ ip)


def real_gain(reference: np.ndarray, observed: np.ndarray) -> float:
    return float(np.real(np.vdot(reference, observed - reference)) /
                 np.vdot(reference, reference).real)


def relative_error(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.linalg.norm(observed - predicted) / np.linalg.norm(observed))


def main() -> None:
    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14 * np.eye(58)  # same ground stabilization as LAB51
    zero = np.zeros_like(c)
    z = np.array(json.loads((WF / "LAB51_TOTAL_PORT_CURRENT_20261105/results.json").read_text(encoding="utf-8"))["fit"]["M2_six6_pF"])
    g_node = np.diag(c.sum(axis=1))
    h = modal_h(l, a)
    k_model = h.T @ g_node @ h + 1e-12 * np.einsum("j,jab->ab", z, basis())
    delta = 0.005  # controlled magnetic admittance scale error, not hardware calibration
    records = []
    for f in FREQ:
        s = 1j * 2 * np.pi * f
        for term in ("open", "short"):
            nominal = input_current(port_y(s, l, r, zero, a), term)
            model_nominal = input_current(port_y(s, l, r, zero, a) + s*k_model, term)
            full_nominal = input_current(port_y(s, l, r, c, a), term)
            pure_truth = input_current(port_y(s, l/(1+delta), r/(1+delta), zero, a), term)
            full_truth = input_current(port_y(s, l/(1+delta), r/(1+delta), c, a), term)
            records.append((f, term, nominal, model_nominal, full_nominal, pure_truth, full_truth))
    by_term = {term: [row for row in records if row[1] == term] for term in ("open", "short")}
    oc = by_term["open"]
    sc = by_term["short"]
    nom_oc, model_oc, full_nom_oc, pure_oc, full_oc = (np.array([x[k] for x in oc]) for k in (2, 3, 4, 5, 6))
    nom_sc, model_sc, full_nom_sc, pure_sc, full_sc = (np.array([x[k] for x in sc]) for k in (2, 3, 4, 5, 6))
    gamma_pure = real_gain(nom_oc, pure_oc)
    gamma_full = real_gain(nom_oc, full_oc)
    gamma_additive = real_gain(nom_oc, full_oc-full_nom_oc+nom_oc)
    gamma_model_nominal = real_gain(nom_oc, full_nom_oc-model_oc+nom_oc)
    gamma_model_perturbed = real_gain(nom_oc, full_oc-model_oc+nom_oc)
    results = {
        "source": "LAB33 56-turn COMSOL R/L/C; four-terminal Kron reduction from LAB37",
        "source_sha256": {name: hashlib.sha256((WF / "LAB33_CLOSEDLOOP_4T_20261020" / name).read_bytes()).hexdigest()
                          for name in ("LAB30_L56_100KHZ_20261020.csv", "LAB30_R56_100KHZ_20261020.csv", "LAB29_CNODE_IW56_20261020.csv")},
        "frequency_hz": FREQ.tolist(),
        "controlled_true_gamma": delta,
        "gamma_from_open_magnetic_only": gamma_pure,
        "short_magnetic_only_error_before": relative_error(pure_sc, nom_sc),
        "short_magnetic_only_error_after": relative_error(pure_sc, (1+gamma_pure)*nom_sc),
        "gamma_from_open_full_without_cap_deembedding": gamma_full,
        "short_full_error_before": relative_error(full_sc, nom_sc),
        "short_full_error_after": relative_error(full_sc, (1+gamma_full)*nom_sc),
        "open_full_error_after": relative_error(full_oc, (1+gamma_full)*nom_oc),
        "gamma_open_with_oracle_full_capacitance_background": gamma_additive,
        "open_full_oracle_background_error_before": relative_error(full_oc, full_nom_oc),
        "open_full_oracle_background_error_after": relative_error(full_oc, full_nom_oc+gamma_additive*nom_oc),
        "short_full_oracle_background_error_before": relative_error(full_sc, full_nom_sc),
        "short_full_oracle_background_error_after": relative_error(full_sc, full_nom_sc+gamma_additive*nom_sc),
        "gamma_open_six_coefficient_nominal_teacher": gamma_model_nominal,
        "gamma_open_six_coefficient_perturbed_teacher": gamma_model_perturbed,
        "six_coefficient_short_nominal_error_before": relative_error(full_nom_sc, model_sc),
        "six_coefficient_short_nominal_error_after": relative_error(full_nom_sc, model_sc+gamma_model_nominal*nom_sc),
        "six_coefficient_short_perturbed_error_before": relative_error(full_sc, model_sc),
        "six_coefficient_short_perturbed_error_after": relative_error(full_sc, model_sc+gamma_model_perturbed*nom_sc),
        "note": "Synthetic scalar perturbation only. Full-model total impedances include capacitance/ground; no independent hardware or frequency-dependent R/L truth."
    }
    assert abs(gamma_pure-delta) < 1e-7
    with (OUT / "per_frequency.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["frequency_hz", "termination", "I_mag_nom_re_A", "I_mag_nom_im_A",
                         "I_model_nom_re_A", "I_model_nom_im_A", "I_full_nom_re_A", "I_full_nom_im_A", "I_pure_truth_re_A", "I_pure_truth_im_A", "I_full_truth_re_A", "I_full_truth_im_A"])
        for f, term, nominal, model_nominal, full_nominal, pure_truth, full_truth in records:
            writer.writerow([f, term, nominal.real, nominal.imag, model_nominal.real, model_nominal.imag, full_nominal.real, full_nominal.imag,
                             pure_truth.real, pure_truth.imag, full_truth.real, full_truth.imag])
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
