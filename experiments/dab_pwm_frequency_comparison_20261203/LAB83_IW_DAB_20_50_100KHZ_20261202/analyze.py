"""IW DAB frequency comparison using archived and newly simulated four-terminal data."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FD_DIR = ROOT / 'LAB80_RAW_SPECTRAL_DISJOINT_CROSSCHECK_20261123'
sys.path.insert(0, str(FD_DIR))
from spectral_port_fit import fit as frequency_fit

event_model = runpy.run_path(str(ROOT / 'LAB79_TD_EDGEFFT_HARDWARE_SCREEN_20261123/run.py'))
windows_model = event_model['v']
support = event_model['s']
DT = event_model['DT']
RATES = [20_000, 50_000, 100_000]
SOURCES = ['H0', 'H2']
N100 = 2000


def stretch_cycle(v, n):
    """Preserve complete neighborhoods, via the LAB82B phase/group construction."""
    ratio = n // N100
    dv = (v - np.roll(v, 1, axis=0)) @ support['D'].T
    edges = np.sort(np.r_[dv.argmax(axis=0), dv.argmin(axis=0)])
    assert len(np.unique(edges)) == 4
    gaps = np.diff(np.r_[edges, edges[0] + N100])
    start = edges[(int(gaps.argmax()) + 1) % len(edges)]
    old_edges = np.sort((edges - start) % N100)
    half = round(400e-9 / DT)
    groups = np.split(old_edges, np.flatnonzero(np.diff(old_edges) > 2 * half) + 1)
    assert len(groups) > 1
    anchors = np.array([[g[0]-half, g[-1]+half] for g in groups])
    shifts = np.array([(ratio-1) * ((g[0]+g[-1])//2) for g in groups])
    stretched = (anchors + shifts[:, None]).ravel()
    original = anchors.ravel()
    old_t = np.interp(np.arange(n), np.r_[stretched-n, stretched, stretched+n],
                      np.r_[original-N100, original, original+N100])
    old_t = np.roll(old_t+start, ratio*start)
    result = np.column_stack([np.interp(old_t, np.arange(N100), q, period=N100) for q in v.T])
    new_edges = np.concatenate([g+shift for g, shift in zip(groups, shifts)]) + ratio*start
    offsets = np.arange(-half, half+1)
    for old_edge, new_edge in zip(old_edges+start, new_edges):
        np.testing.assert_allclose(result[(new_edge+offsets) % n], v[(old_edge+offsets) % N100], atol=1e-10, rtol=0)
    return result


def replay(voltage, n, l, r, c, incidence):
    v = np.stack([stretch_cycle(record, n) for record in voltage], axis=-1)
    delta = (1-np.exp(-2j*np.pi*np.fft.rfftfreq(n, DT)*DT))/DT
    admittance = np.array([support['port_y'](z, l, r, c, incidence) for z in delta])
    i = np.fft.irfft(admittance @ np.fft.rfft(v, axis=0), n=n, axis=0)
    ii = np.arange(8*n+1)
    return {name: np.column_stack([ii*DT, v[ii%n, :, k], i[ii%n, :, k]]) for k, name in enumerate(SOURCES)}


def check_periodic_time_step(record, n, l, r, c, incidence):
    """Check the new 50-kHz replay by an independent nodal time step and periodic state closure."""
    ports = [0, 28, 29, 57]
    inside = [k for k in range(len(c)) if k not in ports]
    ap, ai = incidence[ports], incidence[inside]
    cpp, cpi = c[np.ix_(ports, ports)], c[np.ix_(ports, inside)]
    cip, cii = c[np.ix_(inside, ports)], c[np.ix_(inside, inside)]
    matrix = np.block([[r+l/DT, -ai.T], [ai, cii/DT]])
    memory = np.block([[l/DT, np.zeros((len(l), len(inside)))],
                       [np.zeros((len(inside), len(l))), cii/DT]])
    advance = np.linalg.solve(matrix, memory)
    voltage, truth = record[:n, 1:5], record[:n, 5:9]
    dv = voltage - np.roll(voltage, 1, axis=0)
    rhs = np.concatenate((voltage @ ap, -dv @ cip.T/DT), axis=1)
    drive = np.linalg.solve(matrix, rhs.T).T
    state = np.zeros(len(matrix))
    for forcing in drive:
        state = advance @ state + forcing
    initial = np.linalg.solve(np.eye(len(matrix))-np.linalg.matrix_power(advance, n), state)
    state = initial
    pred = np.empty_like(truth)
    for k, forcing in enumerate(drive):
        future = advance @ state + forcing
        pred[k] = ap @ future[:len(l)] + (cpp @ dv[k] + cpi @ (future[len(l):]-state[len(l):]))/DT
        state = future
    closure = float(np.linalg.norm(state-initial)/np.linalg.norm(initial))
    difference = float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))
    assert closure < 1e-7 and difference < 1e-7, (closure, difference)
    return dict(periodic_state_closure_relative=closure, time_step_vs_spectral_current_relative=difference)


def edges(case, n):
    """LAB76 physical transition detector, with levels estimated on two complete periods."""
    voltage = case['data'][:, 1:3]
    levels = np.quantile(voltage[3*n:5*n], [.1, .9], axis=0)
    span = levels[1] - levels[0]
    assert np.all(span > 1)
    events = []
    for side, wave in enumerate(voltage.T):
        low, high = levels[0, side] + np.array([.25, .75]) * span[side]
        middle = (low+high)/2
        state = bool(wave[0] > middle)
        last = -1000
        delta = np.diff(wave, prepend=wave[0])
        for k in range(1, len(wave)):
            direction = (1 if wave[k] >= high else 0) if not state else (-1 if wave[k] <= low else 0)
            if k-last < 30 or not direction:
                continue
            future = wave[k:k+15]
            if np.mean(direction*(future-middle) > 0) < .8:
                continue
            start = max(1, k-15)
            center = start+int(np.argmax(abs(delta[start:min(len(wave), k+16)])))
            events.append(dict(center_index=center, center_us=center*DT*1e6, side=side,
                               type=('primary_' if side == 0 else 'secondary_')+('rise' if direction == 1 else 'fall'),
                               confirmation_complete=len(future) == 15))
            state = not state
            last = k
    return sorted(events, key=lambda e: e['center_index']), span


def prepare(raw, lp, rp):
    case = windows_model['adapter']['prepare'](raw, lp, rp, np.zeros((4, 4)), False, False)
    case['F'] = np.linalg.solve(lp+DT*rp, lp)
    gain = np.linalg.solve(lp+DT*rp, DT*np.eye(2))
    mag = np.zeros((len(raw), 2))
    forcing = case['data'][:, 1:3] @ gain.T
    for k in range(1, len(mag)):
        mag[k] = case['F'] @ mag[k-1] + forcing[k]
    case['mag2'] = mag
    return case


def window_split(case, events, span, n, first, stop):
    windows, rejected = windows_model['adaptive_windows'](case, events, span, .01, first*n*DT, stop*n*DT)
    complete = [w for w in windows if w['start'] >= first*n and w['stop'] <= stop*n]
    return complete, len(rejected)+len(windows)-len(complete)


def fit_event_models(case, n, lp, rp):
    events, span = edges(case, n)
    td, td_rejected = window_split(case, events, span, n, 3, 5)
    fd, fd_rejected = window_split(case, events, span, n, 5, 6)
    assert td and fd, (n, td_rejected, fd_rejected)
    assert max(w['stop'] for w in td) <= fd[0]['start']-1
    zt, it = event_model['solve'](case, td)
    w = fd[0]
    zf, info = frequency_fit(case['data'], w['start'], w['stop'], lp, rp)
    known = np.array([30., 50., 80.])
    d = case['derivative_pF']
    control = dict(case, data=case['data'].copy())
    control['data'][:, 4:6] = case['mag2'] + np.column_stack((d[:, 0]*30+d[:, 2]*80, d[:, 1]*50-d[:, 2]*80))
    max_control = float(max(np.max(abs(event_model['solve'](control, td)[0]-known)),
                            np.max(abs(frequency_fit(control['data'], w['start'], w['stop'], lp, rp)[0]-known))))
    assert max_control < 1e-4, (n, max_control)
    return {'TD': zt, 'FD': zf}, dict(train_groups_td=len(td), td_rejected=td_rejected,
                                     td_fit=it, fd_fit=info, fd_rejected=fd_rejected,
                                     fd_selected_event=w['events'], positive_control_max_pF=max_control)


def score_events(case, windows, theta):
    per_event = []
    for w in windows:
        ref, pred, _ = event_model['predict'](case, w, theta)
        _, zero, _ = event_model['predict'](case, w, np.zeros(3))
        relative = event_model['metrics'](ref, pred)
        relative['increment_ratio_pct'] = (100*np.linalg.norm(pred-ref, axis=0) /
                                           np.maximum(np.linalg.norm(zero-ref, axis=0), 1e-20)).tolist()
        relative['center_us'] = w['centers'][0]*DT*1e6
        relative['event_types'] = w['events']
        per_event.append(relative)
    keys = ('channel_pct', 'rms_mA', 'increment_ratio_pct')
    return {**{k+'_p95': np.quantile([row[k] for row in per_event], .95, axis=0).tolist() for k in keys},
            'events': per_event}


def six_records(raw, fs, n, model):
    harmonics = np.arange(int(np.ceil(100_000/fs)), int(2_000_000/fs)+1)
    f = harmonics*fs
    l, r, ground, basis = model
    delta = (1-np.exp(-2j*np.pi*f*DT))/DT
    q = support['D']
    magnetic_y = np.array([q.T @ np.linalg.solve(r+z*l, q) for z in delta])
    out = {}
    for name, record in raw.items():
        z = np.fft.rfft(record[-n-1:-1, 1:], axis=0)/n
        v, i = z[harmonics, :4], z[harmonics, 4:]
        base = np.einsum('hij,hj->hi', magnetic_y, v) + delta[:, None]*(v @ ground.T)
        a = delta[:, None, None]*1e-12*np.einsum('jkl,hl->hkj', basis, v)
        out[name] = (v, i, base, a)
    return harmonics, f, out


def fit_six(data, dimensions):
    _, obs, base, design = data
    design = design[:, :, :dimensions].reshape(-1, dimensions)
    a = np.vstack((design.real, design.imag))
    target = (obs-base).ravel()
    b = np.r_[target.real, target.imag]
    norms = np.linalg.norm(a, axis=0)
    scaled = a / norms
    z, _, rank, sv = np.linalg.lstsq(scaled, b, rcond=None)
    return z/norms, dict(rank=int(rank), condition=float(sv[0]/sv[-1]))


def score_six(data, f, theta):
    _, obs, base, design = data
    pred = base+design[:, :, :len(theta)] @ theta
    out = {}
    for name, mask in [('high_native', f >= 1.1e6), ('high_common', (f >= 1.1e6) & (f % 100_000 == 0))]:
        err = pred[mask]-obs[mask]
        truth = obs[mask]
        out[name] = dict(pct=float(100*np.linalg.norm(err)/np.linalg.norm(truth)),
                         abs_L2_mA=float(1000*np.linalg.norm(err)),
                         port_pct=(100*np.linalg.norm(err, axis=0)/np.linalg.norm(truth, axis=0)).tolist(),
                         frequency_count=int(sum(mask)))
    return out


def operating(raw, n, fs):
    period = raw[-n-1:-1, 1:]
    previous = raw[-2*n-1:-n-1, 1:]
    v, i = period[:, :4], period[:, 4:]
    vd = v @ support['D'].T
    idiff = i @ support['D'].T / 2
    step = (vd - np.roll(vd, 1, axis=0)) / DT
    vswing = np.ptp(np.cumsum(vd - vd.mean(axis=0), axis=0)*DT, axis=0)
    repeat = 100*np.linalg.norm(period-previous, axis=0)/np.linalg.norm(period, axis=0)
    fundamental = 1 + int(np.argmax(abs(np.fft.rfft(vd[:, 0]))[1:round(300_000/fs)+1]))
    assert fundamental == 1, (fs, fundamental)
    return dict(peak_A=float(np.max(abs(i))), primary_volt_seconds_mVs=float(1000*vswing[0]),
                primary_abs_power_W=float(abs(np.mean(vd[:, 0]*idiff[:, 0]))),
                diff_max_dvdt_V_per_ns=(np.max(abs(step), axis=0)*1e-9).tolist(),
                max_terminal_current_cycle_l2_difference_pct=float(np.max(repeat[4:])))


def run_family(family, raw_by_rate, lp, rp, model, pairs):
    work = {}
    for fs, raw in raw_by_rate.items():
        n = round(1/(fs*DT))
        for record in raw.values():
            assert record.shape == (n*8+1, 9) and np.isfinite(record).all()
            np.testing.assert_allclose(record[:, 0], np.arange(len(record))*DT, rtol=0, atol=1e-12)
        cases = {name: prepare(x, lp, rp) for name, x in raw.items()}
        theta, info = fit_event_models(cases['H0'], n, lp, rp)
        ev_test = {}
        event_diagnostics = {}
        for name, case in cases.items():
            event, span = edges(case, n)
            test, rejected = window_split(case, event, span, n, 6, 8)
            assert test, (family, fs, name)
            ev_test[name] = test
            recent = [e for e in event if 6*n <= e['center_index'] < 8*n]
            gaps = [min(abs(p['center_index']-q['center_index']) for q in event if q['side'] != p['side'])*DT for p in recent]
            event_diagnostics[name] = dict(detected_edges=len(recent), score_groups=len(test), rejected_groups=rejected,
                                           single_edge_groups=sum(len(w['centers']) == 1 for w in test),
                                           median_nearest_other_side_edge_ns=float(1e9*np.median(gaps)),
                                           min_scored_group_start_gap_us=float(1e6*DT*min(np.diff([w['centers'][0] for w in test]))) if len(test)>1 else None)
        h, f, periodic = six_records(raw, fs, n, model)
        z3, i3 = fit_six(periodic['H0'], 3)
        z6, i6 = fit_six(periodic['H0'], 6)
        strength = (1000*np.min(abs(periodic['H0'][1]), axis=1) >= 3) & (h % 2 == 1)
        eig = np.zeros((3, 3))
        for value, (i, j) in zip(z6, pairs):
            eig[i, j] = eig[j, i] = value
        details = dict(operating={name: operating(x, n, fs) for name, x in raw.items()},
                       event_diagnostic=event_diagnostics, event_fit=info,
                       three_cap_pF={name: z.tolist() for name, z in theta.items()},
                       harmony_fit=dict(native_bins=len(f), odd_over_3mA=int(sum(strength)),
                                        high_odd_over_3mA=int(sum(strength & (f >= 1.1e6))),
                                        diagonal3=i3, six=i6, six_pF=z6.tolist(), energy_eigenvalues_pF=np.linalg.eigvalsh(eig).tolist()))
        work[fs] = (cases, ev_test, theta, f, periodic, z3, z6, details)
    results = {}
    for fs, (cases, windows, theta, f, periodic, z3, z6, details) in work.items():
        theta_ref = work[100_000][2]
        details['event_scores'] = {condition: {name: score_events(case, windows[condition], param)
                                     for name, param in {**theta, 'zeroC': np.zeros(3),
                                         'TD_from_100k': theta_ref['TD'], 'FD_from_100k': theta_ref['FD']}.items()}
                                   for condition, case in cases.items()}
        details['harmonic_H2_scores'] = {name: score_six(periodic['H2'], f, param)
                                        for name, param in [('background', np.empty(0)), ('diagonal3', z3),
                                            ('six', z6), ('six_from_100k', work[100_000][6])]}
        results[str(fs)] = details
        print(f'{family} {fs//1000} kHz: '+json.dumps(dict(groups=details['event_diagnostic']['H2'],
              td=details['event_scores']['H2']['TD']['channel_pct_p95'], fd=details['event_scores']['H2']['FD']['channel_pct_p95'],
              six=details['harmonic_H2_scores']['six']['high_native']['pct'])), flush=True)
    return results


def main():
    lab51 = runpy.run_path(str(support['WF']/'LAB51_TOTAL_PORT_CURRENT_20261105/run.py'))
    l, r, c, incidence = support['matrices']()
    c = c + 1e-14*np.eye(58)
    q = np.zeros((56, 2)); q[:28, 0] = 1; q[28:, 1] = 1
    lp, rp = q.T@l@q, q.T@r@q
    hmap = support['modal_h'](l, incidence)
    model = (lp, rp, hmap.T@np.diag(c.sum(axis=1))@hmap, np.asarray(lab51['basis']()))
    archives = ROOT/'LAB82B_DAB_RATE_GOAL_EIG_20261201'
    paths = {20_000: {name: archives/f'{name}_20k.csv' for name in SOURCES},
             50_000: {name: HERE/f'{name}_50k.csv' for name in SOURCES},
             100_000: {name: support['FILES']['IW'][name] for name in SOURCES}}
    closedloop = {fs: {name: np.loadtxt(path, delimiter=',') for name, path in p.items()}
                  for fs, p in paths.items() if all(path.is_file() for path in p.values())}
    voltage = [closedloop[100_000][name][-N100-1:-1, 1:5] for name in SOURCES]
    replay_data = {fs: replay(voltage, round(1/fs/DT), l, r, c, incidence) for fs in RATES}
    prior = np.loadtxt(archives/'replay_control_20k_H0.csv', delimiter=',')
    expected_cycle = replay_data[20_000]['H0'][:len(prior)]
    np.testing.assert_allclose(expected_cycle, prior, atol=3e-9, rtol=3e-9)
    replay_check = check_periodic_time_step(replay_data[50_000]['H2'], 4000, l, r, c, incidence)
    source_dir = support['WF']/'LAB33_CLOSEDLOOP_4T_20261020'
    source_files = [HERE/'PLAN.md', Path(__file__), FD_DIR/'spectral_port_fit.py',
                    archives/'replay_control_20k_H0.csv']
    source_files += [source_dir/name for name in ('LAB30_L56_100KHZ_20261020.csv', 'LAB30_R56_100KHZ_20261020.csv', 'LAB29_CNODE_IW56_20261020.csv')]
    source_files += [p for fs in closedloop for p in paths[fs].values()]
    result = {'protocol': (HERE/'PLAN.md').read_text(encoding='utf-8'),
              'replay_controls': {'archived_20k_H0_max_sample_difference': float(np.max(abs(expected_cycle-prior))),
                                  'new_50k_H2_independent_time_step': replay_check},
              'source_sha256': {p.relative_to(ROOT).as_posix(): support['digest'](p) for p in source_files},
              'closedloop_missing_kHz': [fs//1000 for fs in RATES if fs not in closedloop],
              'replay': run_family('replay', replay_data, lp, rp, model, lab51['PAIRS']),
              'closedloop': run_family('closedloop', closedloop, lp, rp, model, lab51['PAIRS'])}
    rows = []
    for family in ['replay', 'closedloop']:
        for fs, d in result[family].items():
            op = d['operating']['H0']; ed = d['event_diagnostic']['H2']; sc = d['event_scores']['H2']; six = d['harmonic_H2_scores']
            rows.append(dict(family=family, fs_kHz=int(fs)//1000, peak_A=op['peak_A'], volt_seconds_mVs=op['primary_volt_seconds_mVs'],
                             nearest_other_side_edge_ns=ed['median_nearest_other_side_edge_ns'],
                             single_edge_groups=ed['single_edge_groups'], test_groups=ed['score_groups'],
                             td_p_pct=sc['TD']['channel_pct_p95'][0], td_s_pct=sc['TD']['channel_pct_p95'][1],
                             fd_p_pct=sc['FD']['channel_pct_p95'][0], fd_s_pct=sc['FD']['channel_pct_p95'][1],
                             td_p_mA=sc['TD']['rms_mA_p95'][0], td_s_mA=sc['TD']['rms_mA_p95'][1],
                             fd_p_mA=sc['FD']['rms_mA_p95'][0], fd_s_mA=sc['FD']['rms_mA_p95'][1],
                             six_pct=six['six']['high_native']['pct'], six_mA=six['six']['high_native']['abs_L2_mA'],
                             six_common_pct=six['six']['high_common']['pct'],
                             six_from_100k_pct=six['six_from_100k']['high_native']['pct'],
                             odd_3mA=d['harmony_fit']['odd_over_3mA']))
    with (HERE/'SUMMARY.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (HERE/'RESULTS.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
