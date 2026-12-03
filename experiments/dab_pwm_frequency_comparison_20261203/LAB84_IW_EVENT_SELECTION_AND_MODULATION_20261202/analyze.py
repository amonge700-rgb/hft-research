"""Truth-free IW three-capacitor comparison at a fixed time-sample budget."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import csv
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAB83 = ROOT / 'LAB83_IW_DAB_20_50_100KHZ_20261202'
previous = runpy.run_path(str(LAB83/'analyze.py'))
support = previous['support']
event_model = previous['event_model']
window_model = previous['windows_model']
dt = previous['DT']


def build_group(case, window, points):
    a, b, y, idx = event_model['old']['build'](case, window, True)
    if points is not None:
        centers = [center-window['start'] for center in window['centers']]
        sel = event_model['old']['core'].select_component_points(len(idx), points, centers)
        assert len(sel) == points
        a, b, y, idx = a[sel], b[sel], y[sel], idx[sel]
    a, b, y = a.reshape(-1, 3), b.reshape(-1, 2), y.ravel()
    q = np.linalg.qr(b, mode='reduced')[0]
    return a-q@(q.T@a), y-q@(q.T@y), idx


def evaluate_fit(groups):
    a = np.vstack([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    idx = np.concatenate([g[2] for g in groups])
    assert len(np.unique(idx)) == len(idx)
    scale = np.linalg.norm(a, axis=0)
    scaled = a/np.maximum(scale, 1e-30)
    theta = np.linalg.lstsq(scaled, y, rcond=1e-10)[0]/np.maximum(scale, 1e-30)
    absolute = np.linalg.svd(a, compute_uv=False)
    sv = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.count_nonzero(sv > 1e-3*sv[0]))
    return theta, dict(time_samples=len(idx), rank=rank, min_singular_A_per_pF=float(absolute[-1]),
                       condition=float(sv[0]/sv[-1]) if sv[-1] > 0 else None,
                       capacitors_pF=theta.tolist(), nonnegative=bool(np.all(theta >= 0)))


def make_record(path, frequency, lp, rp):
    n = round(1/(frequency*dt))
    raw = np.loadtxt(path, delimiter=',')
    assert raw.shape == (8*n+1, 9) and np.isfinite(raw).all(), path
    np.testing.assert_allclose(raw[:, 0], np.arange(len(raw))*dt, rtol=0, atol=1e-12)
    case = previous['prepare'](raw, lp, rp)
    events, span = previous['edges'](case, n)
    voltage_windows = {}
    stages = {'train': (3, 5), 'spectral': (5, 6), 'test': (6, 8)}
    for stage, (first, stop) in stages.items():
        windows, rejected = window_model['adaptive_windows'](case, events, span, .01, first*n*dt, stop*n*dt)
        kept = [w for w in windows if w['start'] >= first*n and w['stop'] <= stop*n]
        voltage_windows[stage] = (kept, dict(accepted=len(kept), boundary_rejected=len(windows)-len(kept),
                                             detector_rejected=rejected))
    mode = path.stem.removesuffix('_80us')
    gate_files = [path.parent/f'{mode}_gates_{s}.csv' for s in ('p', 's')]
    gate_ready = all(file.is_file() for file in gate_files)
    chosen = gate_windows(case, span, n, stages, gate_files) if gate_ready else {k: v[0] for k, v in voltage_windows.items()}
    assert chosen['test'], (path, voltage_windows['test'][1])
    return dict(case=case, **chosen, voltage_only_windows={k: v[1] for k, v in voltage_windows.items()},
                window_source='archived_gate_commands' if gate_ready else 'voltage_hysteresis_and_quiet',
                operating=previous['operating'](raw, n, frequency),
                source=dict(path=path.relative_to(ROOT).as_posix(), sha256=support['digest'](path),
                            gates={f.name: support['digest'](f) for f in gate_files} if gate_ready else {}))


def gate_windows(case, span, period, stages, gate_files):
    events = []
    for side, path in enumerate(gate_files):
        raw = np.loadtxt(path, delimiter=',')
        assert raw.shape[1] == 5 and np.isfinite(raw).all() and np.min(np.diff(raw[:, 0])) >= 0
        state = raw[:, 1:] > 10
        changed = np.any(state[1:] != state[:-1], axis=1)
        samples = np.rint(raw[1:, 0][changed]/dt).astype(int)
        events.extend((index, side) for index in set(samples))
    events.sort()
    groups = []
    for index, side in events:
        if groups and index-groups[-1][-1][0] <= round(1.5e-6/dt):
            groups[-1].append((index, side))
        else:
            groups.append([(index, side)])
    result = {stage: [] for stage in stages}
    for j, group in enumerate(groups):
        first, last = group[0][0], group[-1][0]
        previous = groups[j-1][-1][0] if j else 0
        following = groups[j+1][0][0] if j+1 < len(groups) else len(case['data'])
        start, pre_end = first-80, first-20
        end = min(last+121, following-10)
        if start <= previous or end > len(case['data']):
            continue
        pre = case['data'][start:pre_end+1, 1:3]
        window = dict(start=start, stop=end, pre=np.arange(start, pre_end+1), score=np.arange(first-10, end),
                      centers=sorted(set(i for i, _ in group)),
                      events=['primary_gates' if s == 0 else 'secondary_gates' for s in sorted(set(s for _, s in group))],
                      pre_voltage_std_pct=(100*np.std(pre, axis=0)/span).tolist(),
                      pre_max_voltage_step_pct=(100*np.max(abs(np.diff(pre, axis=0)), axis=0)/span).tolist())
        for stage, (lo, hi) in stages.items():
            if lo*period <= start and end <= hi*period:
                result[stage].append(window)
    return result


def train_methods(record, lp, rp):
    case = record['case']
    windows = record['train']
    spectral = record['spectral']
    assert windows and spectral
    assert max(w['stop'] for w in windows) <= spectral[0]['start']-1
    reusable = {j: build_group(case, w, 80) for j, w in enumerate(windows) if w['stop']-w['start'] >= 80}
    candidate_pairs = list(itertools.combinations(reusable, 2))
    # Ranking depends on projected voltage columns at exactly the same sampling points.
    info_value = {pair: float(np.linalg.svd(np.vstack([reusable[k][0] for k in pair]), compute_uv=False)[-1])
                  for pair in candidate_pairs}
    picked = {'TD_all': tuple(range(len(windows)))}
    if len(reusable) >= 2:
        picked['TD_uniform_160'] = (next(iter(reusable)), next(reversed(reusable)))
        picked['TD_information_160'] = max(candidate_pairs, key=info_value.__getitem__)
    single = next((j for j, w in enumerate(windows) if w['stop']-w['start'] >= 160), None)
    if single is not None:
        picked['TD_single_160'] = (single,)
    known = np.array([30., 50., 80.])
    control = dict(case, data=case['data'].copy())
    derivative = case['derivative_pF']
    control['data'][:, 4:6] = case['mag2'] + np.column_stack((derivative[:, 0]*30+derivative[:, 2]*80,
                                                           derivative[:, 1]*50-derivative[:, 2]*80))
    fits = {}
    for method, indices in picked.items():
        points = {'TD_all': None, 'TD_single_160': 160}.get(method, 80)
        groups = [reusable[j] if points == 80 else build_group(case, windows[j], points) for j in indices]
        theta, result = evaluate_fit(groups)
        assert method == 'TD_all' or result['time_samples'] == 160
        if result['rank'] == 3:
            p, _ = evaluate_fit([build_group(control, windows[j], points) for j in indices])
            assert np.max(abs(p-known)) < 1e-4
        if method == 'TD_single_160':
            prior, _ = event_model['old']['fit'](case, [windows[indices[0]]], True, 160)
            np.testing.assert_allclose(theta, prior, rtol=1e-7, atol=1e-6)
        result.update(group_indices=list(indices), event_types=[windows[j]['events'] for j in indices])
        fits[method] = result
    sw = spectral[0]
    theta, fdi = previous['frequency_fit'](case['data'], sw['start'], sw['stop'], lp, rp)
    p, _ = previous['frequency_fit'](control['data'], sw['start'], sw['stop'], lp, rp)
    if fdi['rank'] == 3:
        assert np.max(abs(p-known)) < 1e-4
    fits['FD_one_group'] = dict(**fdi, time_samples=fdi['time_points'], capacitors_pF=theta.tolist(), nonnegative=bool(np.all(theta >= 0)),
                                event_types=[sw['events']])
    fits['zeroC'] = dict(capacitors_pF=[0., 0., 0.], time_samples=0)
    return fits, dict(training_group_count=len(windows), eligible_pair_count=len(candidate_pairs),
                      pair_scores=[dict(groups=list(pair), min_singular_A_per_pF=value) for pair, value in info_value.items()],
                      group_first_us=[w['centers'][0]*dt*1e6 for w in windows])


def compare(paths, train_targets, lp, rp):
    records = {name: make_record(path, frequency, lp, rp) for name, (path, frequency) in paths.items()}
    details = {}
    rows = []
    for name, targets in train_targets.items():
        fits, selection = train_methods(records[name], lp, rp)
        scores = {}
        for target in targets:
            rec = records[target]
            scores[target] = {}
            for method, stats in fits.items():
                score = previous['score_events'](rec['case'], rec['test'], np.array(stats['capacitors_pF']))
                scores[target][method] = score
                pct = score['channel_pct_p95']; rms = score['rms_mA_p95']
                rows.append(dict(train=name, test=target, method=method, groups=len(rec['test']),
                                 training_time_samples=stats['time_samples'], rank=stats.get('rank'),
                                 training_min_singular_A_per_pF=stats.get('min_singular_A_per_pF'),
                                 ip_pct=pct[0], is_pct=pct[1], ip_rms_mA=rms[0], is_rms_mA=rms[1],
                                 nonnegative=stats.get('nonnegative')))
        details[name] = dict(fits=fits, selection=selection, scores=scores)
    records_info = {name: {**{k: rec[k] for k in ('operating', 'source', 'voltage_only_windows', 'window_source')},
                           'window_counts': {k: len(rec[k]) for k in ('train', 'spectral', 'test')},
                           'gate_pre_quality': {k: [{name: w[name] for name in ('pre_voltage_std_pct', 'pre_max_voltage_step_pct')} for w in rec[k]]
                                                for k in ('train', 'spectral', 'test')} if rec['window_source'] == 'archived_gate_commands' else {}}
                    for name, rec in records.items()}
    return dict(records=records_info, trains=details), rows


def main():
    l, r, _, _ = support['matrices']()
    q = np.zeros((56, 2)); q[:28, 0] = 1; q[28:, 1] = 1
    lp, rp = q.T@l@q, q.T@r@q
    lab48 = support['WF']/'LAB48_TPS_MATCHED_DEADTIME_20261101'
    lab38 = support['WF']/'LAB38_FOUR_CURRENT_DAB_20261026'
    for matrix in ('LAB29_CNODE_IW56_20261020.csv', 'LAB30_L56_100KHZ_20261020.csv', 'LAB30_R56_100KHZ_20261020.csv'):
        assert support['digest'](lab48/matrix) == support['digest'](lab38/matrix)
    lab82 = ROOT/'LAB82B_DAB_RATE_GOAL_EIG_20261201'
    rate_paths = {20_000: [lab82/'H0_20k.csv', lab82/'H2_20k.csv'],
                  50_000: [LAB83/'H0_50k.csv', LAB83/'H2_50k.csv'],
                  100_000: [support['FILES']['IW'][k] for k in ('H0', 'H2')]}
    paths = {}
    splits = {}
    for frequency, (h0, h2) in rate_paths.items():
        label = f'{frequency//1000}k_'
        paths[label+'H0'], paths[label+'H2'] = (h0, frequency), (h2, frequency)
        splits[label+'H0'] = [label+'H2']
    rates, scores = compare(paths, splits, lp, rp)
    mod_paths = {'SPS': (lab48/'sps_80us.csv', 100_000), 'TPS': (lab48/'tps_80us.csv', 100_000),
                 'TPS_bus110': (lab48/'tps_bus110_80us.csv', 100_000)}
    modulation, mod_scores = compare(mod_paths, {k:list(mod_paths) for k in ['SPS', 'TPS']}, lp, rp)
    scores += mod_scores
    for row in scores:
        if row['method'] in ('TD_uniform_160', 'TD_information_160', 'TD_all'):
            print(row['train'], '->', row['test'], row['method'], 'mA', round(row['ip_rms_mA'], 2), round(row['is_rms_mA'], 2))
    result = dict(protocol=(HERE/'PLAN.md').read_text(encoding='utf-8'), rates=rates, modulation=modulation)
    (HERE/'RESULTS.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    with (HERE/'SCORES.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0])); writer.writeheader(); writer.writerows(scores)


if __name__ == '__main__':
    main()
