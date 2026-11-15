"""One local Ck change in a full ladder; no unrestricted parameter inversion."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import time
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'experiment51_ren_pwm_modal_bridge_20261015'
OUT = ROOT/'results'
spec = importlib.util.spec_from_file_location('ren_bridge', PREVIOUS/'run.py')
bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
fixture = loadmat(PREVIOUS/'results/ren_original.mat')
A, C, L, R = (fixture[key] for key in ('A', 'C', 'L', 'R'))
CK = np.repeat([13e-12, 26e-12], 10)
LABELS = [f'{w}{k+1:02d}' for w in ('P', 'S') for k in range(10)]
T = np.array([[1, -1, 0, 0], [0, 0, 1, -1],
              [1, 1, 0, 0], [0, 0, 1, 1]])/np.sqrt(2)


def prepare(freq, ports, vp, lscale=1., rscale=1.):
    w = 2j*np.pi*freq
    z = rscale*R[None]+w[:, None, None]*lscale*L[None]
    y = A[None]@np.linalg.solve(z, np.broadcast_to(A.T, (len(w), 20, 22)))+w[:, None, None]*C
    inner = np.setdiff1d(np.arange(22), ports)
    yii = y[:, inner][:, :, inner]
    k = np.linalg.inv(yii)
    bi, bp = A[inner], A[ports]
    ypi, yip = y[:, ports][:, :, inner], y[:, inner][:, :, ports]
    v = np.zeros((len(w), 22), complex); v[:, ports] = vp
    v[:, inner] = -(k@yip@vp[:, :, None])[:, :, 0]
    ip = (y[:, ports]@v[:, :, None])[:, :, 0]
    kb = k@bi
    g = bp[None]-ypi@kb
    bvk = v@A
    numerator = w[:, None, None]*g*bvk[:, None, :]*CK[None, None, :]
    denominator = w[:, None]*np.einsum('im,fim->fm', bi, kb)*CK
    return ip, numerator, denominator


def real_features(value, weight):
    weighted = value*weight[:, None]
    return np.r_[weighted.real.ravel(), weighted.imag.ravel()]


class Pathway:
    def __init__(self, name, freq, ports, vp, transform, weight):
        self.name, self.freq, self.ports, self.vp = name, freq, ports, vp
        self.transform, self.weight = transform, weight
        self.ip, num, self.den = prepare(freq, ports, vp)
        self.num = np.einsum('cp,fpm->fcm', transform, num)
        self.j = np.column_stack([real_features(self.num[:, :, k], weight) for k in range(20)])
        nuisance = []
        h = 1e-4
        for which in ('l', 'r'):
            scale = {'lscale': np.exp(h)} if which == 'l' else {'rscale': np.exp(h)}
            minus = {'lscale': np.exp(-h)} if which == 'l' else {'rscale': np.exp(-h)}
            plus_ip = prepare(freq, ports, vp, **scale)[0]
            minus_ip = prepare(freq, ports, vp, **minus)[0]
            nuisance.append(self.encode((plus_ip-minus_ip)/(2*h)))
        for p in range(len(ports)):
            gain = np.zeros_like(self.ip); gain[:, p] = self.ip[:, p]
            nuisance.append(self.encode(gain))
        nuisance = np.column_stack(nuisance)
        scale = np.maximum(np.linalg.norm(nuisance, axis=0), 1e-30)
        u, s, _ = np.linalg.svd(nuisance/scale, full_matrices=False)
        self.q = u[:, s > s[0]*1e-10]

    def encode(self, raw):
        return real_features(raw@self.transform.T, self.weight)

    def delta(self, location, amplitude):
        value = self.num[:, :, location]*(amplitude/(1+self.den[:, location]*amplitude))[:, None]
        return real_features(value, self.weight)

    def profile(self, observation):
        costs, amplitudes = [], []
        grid = np.linspace(-.25, .25, 11)
        for location in range(20):
            def cost(amplitude):
                error = self.delta(location, amplitude)-observation
                return float(error@error)
            grid_cost = [cost(a) for a in grid]
            best = int(np.argmin(grid_cost))
            lo, hi = grid[max(0, best-1)], grid[min(10, best+1)]
            result = minimize_scalar(cost, bounds=(lo, hi), method='bounded',
                                     options={'xatol': 1e-9, 'maxiter': 50})
            if not result.success:
                raise RuntimeError(f'amplitude optimizer failed: {self.name} {location}')
            candidates = [(result.fun, result.x), (grid_cost[best], grid[best])]
            value, estimate = min(candidates)
            costs.append(value); amplitudes.append(estimate)
        return np.array(costs), np.array(amplitudes)

    def audit(self):
        projected = self.j-self.q@(self.q.T@self.j)
        singular = np.linalg.svd(self.j, compute_uv=False)
        conditional = np.linalg.svd(projected, compute_uv=False)
        norms = np.linalg.norm(self.j, axis=0)
        return dict(measurement_real_dimension=len(self.j),
                    target_singular_values=singular.tolist(), conditional_singular_values=conditional.tolist(),
                    relative_rank=int(sum(singular > singular[0]*1e-8)),
                    conditional_relative_rank=int(sum(conditional > max(conditional[0]*1e-8, 1e-10))),
                    one_location_amplitude_std=(1/np.maximum(norms, 1e-30)).tolist(),
                    conditional_one_location_amplitude_std=(1/np.maximum(np.linalg.norm(projected, axis=0), 1e-30)).tolist())


def checks(paths):
    previous = json.loads((PREVIOUS/'results/summary.json').read_text())
    for name, expected in previous['source_hashes'].items():
        assert hashlib.sha256((bridge.SOURCE/name).read_bytes()).hexdigest() == expected
    assert all(np.linalg.eigvalsh(m).min() > 0 for m in (C, L, R))
    max_error = 0.
    for f in (1e5, 9e5, 19e5):
        ports = np.array([0, 10, 11, 21]); vp = bridge.VP[:, int(f/bridge.FSW)][None]
        ip, num, den = prepare(np.array([f]), ports, vp)
        for k in (0, 9, 10, 19):
            for amplitude in (-.2, .2):
                changed = C+amplitude*CK[k]*np.outer(A[:, k], A[:, k])
                direct = bridge.solve(A, changed, R+2j*np.pi*f*L, f, ports, vp[0])[1]
                fast = ip[0]+num[0, :, k]*amplitude/(1+den[0, k]*amplitude)
                max_error = max(max_error, float(np.linalg.norm(direct-fast)/np.linalg.norm(direct)))
    assert max_error < 1e-9
    fd = max(float(np.linalg.norm(p.j-np.column_stack([(p.delta(k, 1e-4)-p.delta(k, -1e-4))/2e-4
                                                      for k in range(20)]))/np.linalg.norm(p.j)) for p in paths)
    assert fd < 1e-5
    p = paths[2]
    jcm = np.column_stack([real_features((p.num[:, :, k]@T.T), p.weight) for k in range(20)])
    orthogonal = float(np.linalg.norm(jcm.T@jcm-p.j.T@p.j)/np.linalg.norm(p.j.T@p.j))
    assert orthogonal < 1e-10
    samples = []
    for k in range(20):
        spectrum = np.zeros((4, bridge.N//2+1), complex)
        spectrum[:, bridge.ACTIVE] = p.num[:, :, k].T
        samples.append((np.fft.irfft(spectrum*bridge.N, n=bridge.N, axis=1)/bridge.SIGMA).ravel())
    jt = np.array(samples).T
    parseval = float(np.linalg.norm(jt.T@jt-p.j.T@p.j)/np.linalg.norm(p.j.T@p.j))
    assert parseval < 1e-10
    return dict(rank_one_direct_error=max_error, fd_relative_error=fd,
                terminal_dmcm_fisher_error=orthogonal, pwm_parseval_error=parseval,
                source_hashes=previous['source_hashes'])


def main():
    tic = time.perf_counter(); OUT.mkdir(exist_ok=True)
    print('OUTPUT_DIRECTORY', OUT, flush=True)
    fs = np.arange(1, 2001)*1e3
    fp = bridge.ACTIVE*bridge.FSW
    paths = [Pathway('sweep_ODPA', fs, np.array([0]), np.ones((len(fs), 1)), np.eye(1), np.full(len(fs), 1e6)),
             Pathway('pwm_DM2', fp, np.array([0, 10, 11, 21]), bridge.VP[:, bridge.ACTIVE].T,
                     T[:2], np.full(len(fp), np.sqrt(2*bridge.N)/bridge.SIGMA)),
             Pathway('pwm_terminal4', fp, np.array([0, 10, 11, 21]), bridge.VP[:, bridge.ACTIVE].T,
                     np.eye(4), np.full(len(fp), np.sqrt(2*bridge.N)/bridge.SIGMA))]
    verification = checks(paths)
    all_rows, reports, dictionaries = [], {}, {}
    for p in paths:
        print('path', p.name, 'audit complete', flush=True)
        noiseless = []
        for k in range(20):
            for amp in (-.2, -.1, -.05, .05, .1, .2):
                signal = p.delta(k, amp)
                costs, estimates = p.profile(signal)
                costs[k] = np.inf
                nearest = int(np.argmin(costs))
                row = dict(path=p.name, location=LABELS[k], amplitude=amp,
                           detection_distance=float(np.linalg.norm(signal)),
                           nearest_location=LABELS[nearest], nearest_amplitude=float(estimates[nearest]),
                           nearest_profiled_distance=float(np.sqrt(costs[nearest])))
                noiseless.append(row); all_rows.append(row)
        print('path', p.name, '120 noiseless profiles complete', flush=True)
        trials = []
        for k in range(20):
            for sign in (-1, 1):
                for repeat in range(4):
                    seed = 520000+100*k+10*(sign+1)+repeat
                    rng = np.random.default_rng(seed)
                    amplitude = sign*.13
                    signal = p.delta(k, amplitude)
                    obs = signal+rng.normal(size=len(signal))
                    costs, estimates = p.profile(obs)
                    best = float(costs.min())
                    candidates = np.flatnonzero(costs <= best+9)
                    detected = float(obs@obs-best) >= 25
                    accepted = detected and len(candidates) == 1
                    trials.append(dict(seed=seed, location=LABELS[k], amplitude=amplitude,
                                       detected=bool(detected), accepted=bool(accepted),
                                       candidates=[LABELS[x] for x in candidates],
                                       true_in_candidates=bool(k in candidates),
                                       correct_unique=bool(accepted and candidates[0] == k),
                                       wrong_unique=bool(accepted and candidates[0] != k),
                                       true_location_amplitude_error=float(estimates[k]-amplitude)))
        healthy = []
        for seed in range(64):
            obs = np.random.default_rng(529000+seed).normal(size=p.j.shape[0])
            costs, _ = p.profile(obs)
            detected = float(obs@obs-costs.min()) >= 25
            candidates = np.flatnonzero(costs <= costs.min()+9)
            healthy.append(dict(seed=529000+seed, false_detection=bool(detected),
                                false_unique=bool(detected and len(candidates) == 1)))
        summary = {key: float(np.mean([x[key] for x in trials])) for key in
                   ('detected', 'accepted', 'correct_unique', 'wrong_unique', 'true_in_candidates')}
        summary.update(healthy_false_detection=float(np.mean([x['false_detection'] for x in healthy])),
                       healthy_false_unique=float(np.mean([x['false_unique'] for x in healthy])),
                       amplitude_rmse_given_true_location=float(np.sqrt(np.mean([x['true_location_amplitude_error']**2 for x in trials]))),
                       noiseless_profile_distance_min=float(min(x['nearest_profiled_distance'] for x in noiseless)),
                       noiseless_distance_ge8_rate=float(np.mean([x['nearest_profiled_distance'] >= 8 for x in noiseless])))
        reports[p.name] = dict(audit=p.audit(), summary=summary, trials=trials, healthy=healthy)
        dictionaries[p.name] = np.array([p.delta(k, a) for k in range(20) for a in (-.2, -.1, -.05, .05, .1, .2)])
        print(p.name, json.dumps(summary), flush=True)
    with (OUT/'noiseless.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    np.savez_compressed(OUT/'dictionaries.npz', **dictionaries)
    report = dict(experiment='EXP-052', status='completed', verification_status='IDEAL_LADDER_ONLY',
                  checks=verification, paths=reports, labels=LABELS, gnn_trained=False,
                  nonlinear_background_known=True, background_conditional_audit_only=True,
                  runtime_seconds=time.perf_counter()-tic)
    (OUT/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('complete seconds', report['runtime_seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Writable result directory; default: experiment/results')
    args = parser.parse_args()
    if args.output is not None:
        OUT = args.output.resolve()
    main()
