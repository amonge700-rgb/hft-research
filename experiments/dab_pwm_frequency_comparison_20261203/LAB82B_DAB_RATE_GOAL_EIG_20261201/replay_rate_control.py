"""Controlled frequency-grid diagnostic, NOT a 20-kHz DAB plant run.

Run with the same Python as analyze.py. Produces paired periodic voltage/current
CSV records in its input format, plus results from the shared compare function.
"""
import json
from pathlib import Path

import numpy as np

from analyze import HISTORICAL, SAMPLE, basis, compare, matrices, modal_h, port_y


OUT = Path(__file__).resolve().parent
N100 = int(round(10e-6 / SAMPLE))
WANTED_HALF_WINDOW = int(round(0.4e-6 / SAMPLE))


def stretch_cycle(v):
    dm = v[:, [0, 2]] - v[:, [1, 3]]
    dv = dm - np.roll(dm, 1, axis=0)
    edges = np.sort(np.r_[dv.argmax(axis=0), dv.argmin(axis=0)])
    assert len(np.unique(edges)) == 4, edges
    half_width = WANTED_HALF_WINDOW
    # Nearby winding edges are a single event group: preserve the internal skew,
    # including groups that straddle the sampled periodic boundary.
    gaps = np.diff(np.r_[edges, edges[0] + N100])
    start = edges[(gaps.argmax() + 1) % len(edges)]
    old_e = np.sort((edges-start) % N100)
    groups = np.split(old_e, np.flatnonzero(np.diff(old_e)>2*half_width)+1)
    assert len(groups) > 1
    y = np.array([[g[0]-half_width, g[-1]+half_width] for g in groups])
    shifts = np.array([4*((g[0]+g[-1])//2) for g in groups])
    x = (y+shifts[:, None]).ravel()
    y = y.ravel()
    new_e = np.concatenate([g + shift for g, shift in zip(groups, shifts)])
    t = np.arange(5 * N100)
    old_t = np.interp(t, np.r_[x - 5*N100, x, x + 5*N100],
                      np.r_[y - N100, y, y + N100])
    old_t = np.roll(old_t+start, 5*start)
    stretched = np.column_stack([np.interp(old_t, np.arange(N100), q, period=N100) for q in v.T])
    steps = np.arange(-half_width, half_width + 1)
    for e, e_new in zip(old_e+start, new_e+5*start):
        np.testing.assert_allclose(stretched[(e_new+steps) % len(stretched)], v[(e+steps) % N100],
                                   atol=1e-12, rtol=0)
    return stretched, dict(edge_samples_100k=((old_e+start)%N100).tolist(),
                           edge_samples_20k=((new_e+5*start)%(5*N100)).tolist(),
                           group_sizes=[len(g) for g in groups],
                           protected_half_window_ns=half_width*SAMPLE*1e9)


def main():
    l, r, c, a = matrices()
    c = c + 1e-14*np.eye(58)
    hmap = modal_h(l, a)
    gport = hmap.T @ np.diag(c.sum(axis=1)) @ hmap
    model = l, r, c, a, gport, np.asarray(basis())
    results = dict(status="synthetic imposed-voltage periodic replay, not closed-loop or hardware",
                   mapping="preserve four sample neighborhoods around largest signed DM steps (merge overlapping neighborhoods); expand gaps between groups by moving group centers to same normalized phase",
                   source_ports=["P+", "P-", "S+", "S-"], inputs={}, rates=[])
    cases = {100000: [], 20000: []}
    archived = np.stack([np.loadtxt(p, delimiter=',')[-N100-1:-1, 1:5] for p in HISTORICAL], axis=-1)
    generated = [stretch_cycle(archived[:, :, j]) for j in range(2)]
    voltages = [archived, np.stack([v for v, _ in generated], axis=-1)]
    for fs, vc in zip(cases, voltages):
        n = len(vc)
        f = np.fft.rfftfreq(n, SAMPLE)
        s = (1 - np.exp(-2j * np.pi * f * SAMPLE)) / SAMPLE
        y = np.array([port_y(sh, l, r, c, a) for sh in s])
        ic = np.fft.irfft(np.einsum("hij,hjk->hik", y, np.fft.rfft(vc, axis=0)), n=n, axis=0)
        assert np.isfinite(ic).all()
        for j, name in enumerate(("H0", "H2")):
            path = OUT / f"replay_control_{fs//1000}k_{name}.csv"
            data = np.concatenate((vc[:, :, j], ic[:, :, j]), axis=1)
            # Repeat the periodic solution to make analyze.record's 50-us windows comparable.
            count = int(round(100e-6/SAMPLE))
            assert count % n == 0
            out = np.column_stack((np.arange(count+1)*SAMPLE, data[np.arange(count+1) % n]))
            np.savetxt(path, out, delimiter=",", fmt="%.15e")
            cases[fs].append(path)
            results["inputs"][name] = dict(archive=str(HISTORICAL[j]), **generated[j][1])
    for fs, paths in cases.items():
        result, _ = compare(fs, paths, model)
        assert max(result['full_teacher_replay'][b]['pct'] for b in ('full','high')) < 1e-7
        results["rates"].append(result)
        print(fs, result['odd_candidates'], result['odd_passing'], result['odd_high_passing'], flush=True)
        for row in result['runs']:
            if 'H2' in row:
                print(row['method'], row['budget'], row['harmonics'],
                      [round(row['H2'][b]['pct'], 3) for b in ('full','high','shared_high')],
                      round(row['H2']['high']['train_noise_p95_pct'], 3), flush=True)
            else:
                print(row['method'], row['budget'], row['failure'], flush=True)
    bands = zip(*[[r for r in c['harmonics'] if r['frequency_kHz'] % 200 == 100] for c in results['rates']])
    ratios = [(b['frequency_kHz'], b['V_L2']/a0['V_L2'], b['I_L2_mA']/a0['I_L2_mA'],
               b['cap_sensitivity_mA_per_pF']/a0['cap_sensitivity_mA_per_pF']) for a0,b in bands]
    results['shared_odd_frequency_ratios_20k_over_100k'] = dict(
        columns=['frequency_kHz','voltage','total_current','cap_sensitivity'], rows=ratios)
    (OUT/'replay_control_results.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
