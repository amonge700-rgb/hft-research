"""Small, self-contained matrix loader and least-squares helpers for LAB33.

The two-port admittance deliberately reproduces the obsolete grounded-return
assumption; four-terminal scripts implement the correct boundary separately.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parent


def matrices():
    l = np.loadtxt(ROOT / "LAB30_L56_100KHZ_20261020.csv", delimiter=",")
    r = np.loadtxt(ROOT / "LAB30_R56_100KHZ_20261020.csv", delimiter=",")
    c = np.loadtxt(ROOT / "LAB29_CNODE_IW56_20261020.csv", delimiter=",")
    assert l.shape == r.shape == (56, 56) and c.shape == (58, 58)
    incidence = np.zeros((58, 56))
    for k in range(56):
        start = k if k < 28 else k + 1
        incidence[start, k] = -1
        incidence[start + 1, k] = 1
    return l, r, c, incidence


def magnetic_network():
    l, r, _, incidence = matrices()
    return l, r, incidence


def admittance(l, r, c, incidence, frequency):
    """Historical wrong-boundary two-port calculation, retained as baseline."""
    omega = 2 * np.pi * frequency
    y = incidence @ np.linalg.solve(r + 1j * omega * l, incidence.T) + 1j * omega * c
    boundary = [0, 29]
    interior = [i for i in range(58) if i not in [0, 28, 29, 57]]
    return y[np.ix_(boundary, boundary)] - y[np.ix_(boundary, interior)] @ np.linalg.solve(
        y[np.ix_(interior, interior)], y[np.ix_(interior, boundary)]
    )


def solve(a, y):
    x = np.concatenate((a.real.reshape(-1, a.shape[-1]), a.imag.reshape(-1, a.shape[-1])))
    b = np.r_[y.real.ravel(), y.imag.ravel()]
    scale = np.linalg.norm(x, axis=0)
    assert np.all(scale > 0)
    normalized = x / scale
    beta, _, rank, singular = np.linalg.lstsq(normalized, b, rcond=None)
    return beta / scale, int(rank), float(singular[0] / singular[-1])


chain = SimpleNamespace(matrices=matrices, admittance=admittance)
