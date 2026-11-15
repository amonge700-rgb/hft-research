"""Read-only layered forward-model audit on the saved LAB61 H0 cycle."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\高频变压器")
WF = ROOT / "hft-worktrees/experiments/experiments/workflow1_port_online_identification_20260923"
LAB61 = ROOT / "LAB61_APPROX_PROTOTYPE_DAB_20261112"
sys.path[:0] = [str(WF / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"),
                str(WF / "LAB33_CLOSEDLOOP_4T_20261020")]
from analysis_support import matrices  # noqa: E402
from run import basis, modal_h, port_y  # noqa: E402

DT = 5e-9
F0 = 1e5
N = 2000
EPS = 1e-14


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def score(ref: np.ndarray, candidate: np.ndarray, sl: slice) -> dict:
    a, b = ref[sl], candidate[sl]
    num, den = np.linalg.norm(a-b), np.linalg.norm(a)
    return {"absolute_mA": float(num*1e3), "reference_mA": float(den*1e3),
            "relative_pct": float(100*num/den) if den else None}


def norm(arr: np.ndarray, sl: slice) -> float:
    return float(1e3*np.linalg.norm(arr[sl]))


def real_inner(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.vdot(a, b).real)


def main() -> None:
    wave_path = LAB61 / "approx_dab_80us.csv"
    cap_path = LAB61 / "Cnode_approx_58x58_F.csv"
    turn_path = LAB61 / "Cturn_approx_56x56_F.csv"
    l_path = WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_L56_100KHZ_20261020.csv"
    r_path = WF / "LAB33_CLOSEDLOOP_4T_20261020/LAB30_R56_100KHZ_20261020.csv"
    old_result = ROOT / "LAB62B_RLC_ON_LAB61_20261112/results.json"
    inputs = [wave_path, cap_path, turn_path, l_path, r_path, old_result]
    l, r, _, incidence = matrices()
    cnode = np.loadtxt(cap_path, delimiter=",")
    cturn = np.loadtxt(turn_path, delimiter=",")
    cfull = cnode + EPS*np.eye(58)
    # Cnode = D Cturn D.T is an energy-preserving midpoint map, not itself
    # a Maxwell matrix: its off-diagonals may be positive. Split only in the
    # original 56-conductor Maxwell coordinates, then map each passive part.
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0+k, turn0+k] = 0.5
            d[node0+k+1, turn0+k] = 0.5
    cturn_g = np.diag(cturn.sum(axis=1))
    cturn_i = cturn - cturn_g
    cg = d @ cturn_g @ d.T + EPS*np.eye(58)
    ci = d @ cturn_i @ d.T
    assert cturn.shape == (56, 56) and cfull.shape == (58, 58)
    assert np.all(np.diag(cturn_g) >= -1e-18)
    assert np.linalg.norm(cturn_i @ np.ones(56)) < 1e-18
    assert np.linalg.norm(cfull - cg - ci) < 1e-18
    assert np.linalg.eigvalsh(ci)[0] > -1e-18

    raw = np.loadtxt(wave_path, delimiter=",")
    assert raw.shape == (16001, 9) and np.max(np.abs(np.diff(raw[:, 0])-DT)) < 1e-12
    segment = raw[-N-1:-1]
    v = np.fft.rfft(segment[:, 1:5], axis=0)[1:41]/N
    observed = np.fft.rfft(segment[:, 5:9], axis=0)[1:41]/N
    s = np.array([(1-np.exp(-2j*np.pi*h*F0*DT))/DT for h in range(1, 41)])

    def response(c: np.ndarray) -> np.ndarray:
        return np.array([port_y(sh, l, r, c, incidence) @ vh for sh, vh in zip(s, v)])

    full = response(cfull)
    no_ground = response(ci)
    ground_only = response(cg)
    magnetic_only = response(np.zeros_like(cfull))
    hmap = modal_h(l, incidence)
    static_ci = magnetic_only + s[:, None]*np.einsum("ij,hj->hi", hmap.T @ ci @ hmap, v)
    static_ground = s[:, None]*np.einsum("ij,hj->hi", hmap.T @ cg @ hmap, v)
    legacy_cg = np.diag(cfull.sum(axis=1))
    legacy_static_ground = s[:, None]*np.einsum("ij,hj->hi", hmap.T @ legacy_cg @ hmap, v)
    static_all = static_ci + static_ground
    dynamic_ci_static_ground = no_ground + static_ground

    # Ordered decomposition: its terms sum exactly, but do not imply unique physical currents.
    internal_dynamic_error = no_ground - static_ci
    ground_conditional_error = full - dynamic_ci_static_ground
    total_static_error = full - static_all
    assert np.allclose(internal_dynamic_error + ground_conditional_error,
                       total_static_error, atol=1e-12)
    ground_alone_error = ground_only - magnetic_only - static_ground
    interaction = full - no_ground - ground_only + magnetic_only
    assert np.allclose(ground_alone_error + interaction, ground_conditional_error,
                       atol=1e-12)

    old = json.loads(old_result.read_text(encoding="utf-8"))
    z = np.array(old["A0_z_pF"])
    # Reproduce the already-fitted LAB62B A0 without any refitting here.
    bb = basis()
    six_a0 = magnetic_only + legacy_static_ground + np.stack(
        [sum(zk*1e-12*sh*(bj @ vh) for zk, bj in zip(z, bb))
         for sh, vh in zip(s, v)])

    bands = {"h1_10": slice(0, 10), "h11_20": slice(10, 20),
             "h1_20": slice(0, 20), "h21_40": slice(20, 40)}
    predictions = {"full_teacher": full, "no_ground_counterfactual": no_ground,
                   "fixed_projection_all": static_all,
                   "dynamic_interconductor_plus_fixed_ground": dynamic_ci_static_ground,
                   "LAB62B_A0_frozen": six_a0}
    report = {
        "status": "H0_FORWARD_DIAGNOSTIC_ONLY_NOT_IDENTIFICATION",
        "input_sha256": {str(p): sha(p) for p in inputs},
        "operator": "s_h=(1-exp(-j*2*pi*h*F0*DT))/DT",
        "source_frequency_Hz": F0,
        "sample_step_s": DT,
        "ground_turn_diag_min_F": float(np.diag(cturn_g).min()),
        "ground_turn_diag_max_F": float(np.diag(cturn_g).max()),
        "interturn_row_sum_norm_F": float(np.linalg.norm(cturn_i @ np.ones(56))),
        "interconductor_min_eigen_F": float(np.linalg.eigvalsh(ci)[0]),
        "mapped_capacitance_reconstruction_norm_F": float(np.linalg.norm(cfull - cg - ci)),
        "legacy_node_row_sum_split_interconductor_min_eigen_F": float(
            np.linalg.eigvalsh(cfull-legacy_cg)[0]),
        "scores_vs_observed": {name: {band: score(observed, val, sl) for band, sl in bands.items()}
                               for name, val in predictions.items()},
        "relative_to_full_teacher": {name: {band: score(full, val, sl) for band, sl in bands.items()}
                                     for name, val in predictions.items() if name != "full_teacher"},
        "ordered_decomposition": {},
    }
    for band, sl in bands.items():
        a, b, total = internal_dynamic_error[sl], ground_conditional_error[sl], total_static_error[sl]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        report["ordered_decomposition"][band] = {
            "internal_dynamic_minus_static_mA": norm(internal_dynamic_error, sl),
            "conditional_ground_dynamic_minus_static_mA": norm(ground_conditional_error, sl),
            "total_static_projection_mismatch_mA": norm(total_static_error, sl),
            "ground_alone_error_mA": norm(ground_alone_error, sl),
            "ground_interconductor_interaction_mA": norm(interaction, sl),
            "component_cosine": real_inner(a, b)/(na*nb) if na*nb else None,
            "component_real_inner_mA2": real_inner(a, b)*1e6,
        }
    (HERE / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE / "per_harmonic.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["h", "frequency_Hz", "observed_four_norm_mA",
                         "full_teacher_error_vs_observed_mA", "LAB62B_A0_error_vs_observed_mA",
                         "internal_dynamic_minus_static_mA", "conditional_ground_dynamic_minus_static_mA",
                         "total_static_projection_mismatch_mA", "ground_alone_error_mA",
                         "ground_interconductor_interaction_mA"])
        for k in range(40):
            writer.writerow([k+1, (k+1)*F0, norm(observed, slice(k,k+1)),
                             norm(observed-full, slice(k,k+1)), norm(observed-six_a0, slice(k,k+1)),
                             norm(internal_dynamic_error, slice(k,k+1)),
                             norm(ground_conditional_error, slice(k,k+1)),
                             norm(total_static_error, slice(k,k+1)),
                             norm(ground_alone_error, slice(k,k+1)),
                             norm(interaction, slice(k,k+1))])
    print(json.dumps({"h11_20": report["ordered_decomposition"]["h11_20"],
                      "scores_h11_20": {k:v["h11_20"] for k,v in report["scores_vs_observed"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
