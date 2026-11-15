"""Fixed-terminal undamped mode estimate from the unreduced 56-turn matrices."""
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
L = np.loadtxt(root / "LAB30_L56_100KHZ_20261020.csv", delimiter=",")
R = np.loadtxt(root / "LAB30_R56_100KHZ_20261020.csv", delimiter=",")
C = np.loadtxt(root / "LAB29_CNODE_IW56_20261020.csv", delimiter=",")
A = np.zeros((58, 56))
for k in range(56):
    node = k if k < 28 else k + 1
    A[node, k] = -1
    A[node + 1, k] = 1
inner = [k for k in range(58) if k not in (0, 28, 29, 57)]
Ai = A[inner]
assert np.linalg.matrix_rank(Ai) == 54
for eps_f in (0.0, 1e-14):
    Ci = C[np.ix_(inner, inner)] + eps_f * np.eye(54)
    Q = np.linalg.cholesky(Ci)
    stiffness = Ai @ np.linalg.solve(L, Ai.T)
    whitened = np.linalg.solve(Q, stiffness)
    whitened = np.linalg.solve(Q, whitened.T).T
    eig = np.linalg.eigvalsh((whitened + whitened.T) / 2)
    assert eig.min() > 0
    frequencies = np.sqrt(eig) / (2 * np.pi)
    print(
        f"epsF={eps_f:.0e} modes={len(frequencies)} "
        f"min_Hz={frequencies[0]:.8g} median_Hz={np.median(frequencies):.8g} "
        f"max_Hz={frequencies[-1]:.8g} above_2MHz={sum(frequencies > 2e6)} "
        f"above_80MHz={sum(frequencies > 80e6)} "
        f"fastest_period_ns={1e9/frequencies[-1]:.8g}"
    )
    if eps_f:
        state = np.block(
            [[np.zeros((54, 54)), np.linalg.solve(Ci, Ai)],
             [-np.linalg.solve(L, Ai.T), -np.linalg.solve(L, R)]]
        )
        poles = np.linalg.eigvals(state)
        high = poles[np.imag(poles) > 0]
        modal_hz = np.imag(high) / (2 * np.pi)
        quality = np.imag(high) / (-2 * np.real(high))
        order = np.argsort(modal_hz)
        assert len(high) == 54 and np.all(np.real(high) < 0)
        print(
            f"with_100kHz_R high_mode_Hz={modal_hz[order[-1]]:.8g} "
            f"high_mode_Q={quality[order[-1]]:.8g} "
            f"median_Q={np.median(quality):.8g} max_Q={quality.max():.8g}"
        )
