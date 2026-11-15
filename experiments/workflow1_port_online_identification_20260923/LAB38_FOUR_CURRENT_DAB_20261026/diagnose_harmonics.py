"""Diagnostic decomposition of the saved LAB38 four-current PWM spectrum.

No simulation or parameter retuning: the six-coefficient fit is replayed only
to check consistency with the archived LAB38 result.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"))
sys.path.insert(0, str(HERE.parent / "LAB37_CM_DM_56T_CROSSVALIDATION_20261026"))
from run import PAIRS, S, basis, modal_h, port_y  # noqa: E402
from analysis_support import matrices  # noqa: E402

BANDS = (("0.1–0.5", 1, 5), ("0.6–1.0", 6, 10),
         ("1.1–2.0", 11, 20), ("2.1–4.0", 21, 40))


def norm(x):
    return float(np.linalg.norm(x))


def real_design(a):
    return np.r_[a.real.reshape(-1, 6), a.imag.reshape(-1, 6)]


def main():
    source = HERE / "closedloop_80us_5ns_four_current.csv"
    archived = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == archived["input_sha256"]
    data = np.loadtxt(source, delimiter=",")
    assert data.shape == (16001, 9)
    dt = float(np.median(np.diff(data[:, 0])))
    n = round(10e-6 / dt)
    assert n == 2000
    segment = slice(-n - 1, -1)
    voltage = np.fft.rfft(data[segment, 1:5], axis=0) / n
    observed = np.fft.rfft(data[segment, 5:9], axis=0)[1:41] / n
    f0 = 1 / (n * dt)

    l, r, c_raw, a = matrices()
    c = c_raw + 1e-14 * np.eye(58)
    c_ground = np.diag(c.sum(axis=1))
    c_mutual = c - c_ground
    hmap = modal_h(l, a)
    m_ref = S.T @ hmap.T @ c_mutual @ hmap @ S
    m_ref = (m_ref + m_ref.T) / 2
    gport = hmap.T @ c_ground @ hmap
    z_ref = np.array([m_ref[i, j] for i, j in PAIRS]) / 1e-12
    bases = basis()
    magnetic, full, design, ground = [], [], [], []
    for harmonic in range(1, 41):
        sh = (1 - np.exp(-2j * np.pi * harmonic * f0 * dt)) / dt
        vh = voltage[harmonic]
        magnetic.append(port_y(sh, l, r, np.zeros_like(c), a) @ vh)
        full.append(port_y(sh, l, r, c, a) @ vh)
        ground.append(sh * gport @ vh)
        design.append(np.stack([sh * 1e-12 * bj @ vh for bj in bases], axis=-1))
    magnetic, full, ground, design = map(np.asarray, (magnetic, full, ground, design))
    base = magnetic + ground
    reference = base + np.einsum("hij,j->hi", design, z_ref)
    x = real_design(design[:20])
    scales = np.linalg.norm(x, axis=0)
    y = observed[:20] - base[:20]
    fit_scaled = np.linalg.lstsq(x / scales, np.r_[y.real.ravel(), y.imag.ravel()], rcond=None)[0]
    fitted = base + np.einsum("hij,j->hi", design, fit_scaled / scales)
    reproduced = norm(observed[20:] - fitted[20:]) / norm(observed[20:] - magnetic[20:])
    expected = archived["scores"]["fitted_six_coefficients"]["holdout_h21_40"]["increment_relative_error"]
    assert abs(reproduced - expected) < 1e-10, (reproduced, expected)

    cap = full - magnetic
    replay = observed - full
    reduction = full - reference
    rows = []
    for i in range(40):
        rows.append({
            "harmonic": i + 1, "frequency_MHz": (i + 1) * f0 / 1e6,
            "voltage_norm_V": norm(voltage[i + 1]),
            "observed_current_norm_A": norm(observed[i]),
            "teacher_cap_increment_norm_A": norm(cap[i]),
            "teacher_cap_to_observed_current": norm(cap[i]) / norm(observed[i]),
            "full_replay_residual_norm_A": norm(replay[i]),
            "reduction_residual_norm_A": norm(reduction[i]),
            "full_replay_over_cap": norm(replay[i]) / norm(cap[i]),
            "reduction_over_cap": norm(reduction[i]) / norm(cap[i]),
            "reference_observation_residual_norm_A": norm(reference[i] - observed[i]),
            "fitted_observation_residual_norm_A": norm(fitted[i] - observed[i]),
        })
    with (HERE / "harmonic_diagnostics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for name, first, last in BANDS:
        sl = slice(first - 1, last)
        xb = real_design(design[sl])
        colnorm = np.linalg.norm(xb, axis=0)
        singular = np.linalg.svd(xb / colnorm, compute_uv=False)
        capnorm = norm(cap[sl])
        summary.append({
            "band_MHz": name, "harmonics": [first, last],
            "teacher_cap_increment_norm_A": capnorm,
            "teacher_cap_to_observed_current": capnorm / norm(observed[sl]),
            "full_replay_over_cap": norm(replay[sl]) / capnorm,
            "reduction_over_cap": norm(reduction[sl]) / capnorm,
            "reference_observation_over_cap": norm(reference[sl] - observed[sl]) / capnorm,
            "fitted_observation_over_cap": norm(fitted[sl] - observed[sl]) / capnorm,
            "scaled_design_rank": int(np.linalg.matrix_rank(xb / colnorm)),
            "scaled_design_min_singular": float(singular[-1]),
            "scaled_design_condition": float(singular[0] / singular[-1]),
            "design_column_norm_A_per_pF": colnorm.tolist(),
        })
    result = {
        "source_sha256": archived["input_sha256"],
        "method": "Last 10 us of saved 80 us run, h1–40; exact LAB38 BE symbol and model matrices. No new simulation or frequency selection.",
        "denominator": "Norm of full-56-turn predicted capacitive increment (full minus zero-C magnetic) in each harmonic/band.",
        "bands": summary,
    }
    (HERE / "harmonic_diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(row["teacher_cap_increment_norm_A"] > 0 and row["observed_current_norm_A"] > 0
               and row["full_replay_residual_norm_A"] > 0 and row["reduction_residual_norm_A"] > 0
               for row in rows)
    assert all(item["scaled_design_min_singular"] > 0 for item in summary)

    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "legend.frameon": False})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout="constrained")
    f = np.array([row["frequency_MHz"] for row in rows])
    axs[0, 0].semilogy(f, [row["teacher_cap_increment_norm_A"] for row in rows], "o-", ms=2.4,
                       label="Full-network C increment", color="#246B9A")
    axs[0, 0].semilogy(f, [row["observed_current_norm_A"] for row in rows], ".-", ms=2.4,
                       label="Observed total current", color="#777777")
    axs[0, 0].set(ylabel="Four-current spectral norm (A)", title="a  Signal available at each harmonic")
    axs[0, 0].legend(fontsize=6)
    axs[0, 1].semilogy(f, [row["full_replay_residual_norm_A"] for row in rows], "o-", ms=2.4,
                       label="Observed vs full replay", color="#D28D37")
    axs[0, 1].semilogy(f, [row["reduction_residual_norm_A"] for row in rows], "s-", ms=2.4,
                       label="Full vs reduced reference", color="#A04D70")
    axs[0, 1].semilogy(f, [row["teacher_cap_increment_norm_A"] for row in rows], "--", lw=0.9,
                       label="Full-network C increment", color="#246B9A")
    axs[0, 1].set(ylabel="Four-current spectral norm (A)", title="b  Replay and reduction discrepancies")
    axs[0, 1].legend(fontsize=6)
    xpos = np.arange(len(summary))
    width = .33
    axs[1, 0].bar(xpos - width/2, [100*s["full_replay_over_cap"] for s in summary], width,
                   label="Replay / C increment", color="#D28D37")
    axs[1, 0].bar(xpos + width/2, [100*s["reduction_over_cap"] for s in summary], width,
                   label="Reduction / C increment", color="#A04D70")
    axs[1, 0].axhline(10, lw=.8, ls="--", color="#444444", label="10% visual reference")
    axs[1, 0].set(xticks=xpos, xticklabels=[s["band_MHz"] for s in summary],
                   ylabel="Band residual / C increment (%)", title="c  Predefined candidate bands")
    axs[1, 0].legend(fontsize=6)
    axs[1, 1].bar(xpos, [s["scaled_design_min_singular"] for s in summary], color="#246B9A")
    axs[1, 1].set_yscale("log")
    axs[1, 1].set(xticks=xpos, xticklabels=[s["band_MHz"] for s in summary],
                   ylabel="Smallest normalized singular value", title="d  Six-coordinate excitation")
    for ax in axs.flat:
        ax.set_xlabel("Frequency (MHz)" if ax in axs[0] else "Band (MHz)")
        if ax in axs[0]:
            ax.axvline(2.05, color="#999999", ls=":", lw=.7)
    fig.savefig(HERE / "harmonic_diagnostics.svg")
    fig.savefig(HERE / "harmonic_diagnostics.pdf")
    fig.savefig(HERE / "harmonic_diagnostics.png", dpi=600)
    fig.savefig(HERE / "harmonic_diagnostics.tiff", dpi=600)
    plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
