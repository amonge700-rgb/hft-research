"""Compare H0 and H3 final-cycle stability and physical operating point."""
import json
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
files = {
    "H0": root.parent / "LAB38_FOUR_CURRENT_DAB_20261026" / "closedloop_80us_5ns_four_current.csv",
    "H3": root / "closedloop_80us_5ns_four_current_power2.csv",
}


def summarize(path):
    x = np.loadtxt(path, delimiter=",")
    assert x.shape == (16001, 9) and np.all(np.isfinite(x)), (path, x.shape)
    dt = float(np.median(np.diff(x[:, 0])))
    n = round(1e-5 / dt)
    assert n == 2000 and np.max(np.abs(np.diff(x[:, 0]) / dt - 1)) < 1e-5
    last = x[-n - 1 : -1]
    previous = x[-2 * n - 1 : -n - 1]
    channels = ("vpa", "vpb", "vsa", "vsb", "ipa", "ipb", "isa", "isb")
    relative = np.linalg.norm(last[:, 1:] - previous[:, 1:], axis=0) / np.linalg.norm(last[:, 1:], axis=0)
    vpd = last[:, 1] - last[:, 2]
    vsd = last[:, 3] - last[:, 4]
    vp1 = np.fft.rfft(vpd)[1] / n
    vs1 = np.fft.rfft(vsd)[1] / n
    return {
        "sample_interval_s": dt,
        "samples_per_cycle": n,
        "adjacent_cycle_relative_l2": dict(zip(channels, map(float, relative))),
        "max_cycle_drift": float(np.max(relative)),
        "near_periodic_5pct": bool(np.max(relative) < 0.05),
        "fundamental_secondary_vs_primary_phase_deg": float(np.degrees(np.angle(vs1 / vp1))),
        "primary_terminal_power_mean_W": float(np.mean(last[:, 1] * last[:, 5] + last[:, 2] * last[:, 6])),
        "secondary_terminal_power_mean_W": float(np.mean(last[:, 3] * last[:, 7] + last[:, 4] * last[:, 8])),
        "terminal_current_rms_A": dict(zip(channels[4:], map(float, np.sqrt(np.mean(last[:, 5:9] ** 2, axis=0))))),
    }


result = {name: summarize(path) for name, path in files.items()}
print(json.dumps(result, indent=2))
