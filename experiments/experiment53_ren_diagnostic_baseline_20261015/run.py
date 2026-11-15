"""Original-helper parity and a disclosed automatic Ren-style baseline instance."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
SOURCE = Path('D:/高频变压器/任富强老师代码/~迭代算法整理及判据计算/IterationAftGALV11ForLunWen53')
N = 7


def mdi(sensitivity, residual, per_bucket):
    norm = np.linalg.norm(sensitivity, axis=1)
    correlations = abs(sensitivity@sensitivity.conj().T)/np.maximum(np.outer(norm, norm), 1e-300)
    critical = [0]
    while critical[-1] < len(norm)-1:
        start = critical[-1]
        hits = np.flatnonzero(correlations[start:, start] <= .8)
        end = start+int(hits[0]) if len(hits) else len(norm)-1
        if end <= start:
            raise ValueError('degenerate MDI frequency bucket')
        critical.append(end)
    selected = np.array([start+q*((end-start)//per_bucket)
                         for start, end in zip(critical[:-1], critical[1:])
                         for q in range(per_bucket)])
    se = sensitivity[selected]/norm[selected, None]
    dh = residual[selected]/norm[selected]
    denominator = np.linalg.norm(se, axis=0)*np.linalg.norm(dh)
    score = np.divide(abs(se.conj().T@dh), denominator, out=np.zeros(se.shape[1]), where=denominator > 0)
    return se, dh, score, selected, np.array(critical)


class Network:
    def __init__(self, data, frequency, drive, name, sigma):
        self.a, self.c, self.r, self.l = (data[key] for key in ('A', 'C', 'R', 'L'))
        self.parameters = data['full_parameters'].ravel()
        self.ck = self.parameters[N:2*N]
        self.frequency, self.drive, self.name, self.sigma = frequency, drive, name, sigma
        self.w = 2j*np.pi*frequency
        self.z = self.r[None]+self.w[:, None, None]*self.l[None]
        self.zi = np.linalg.inv(self.z)
        self.yr = self.a[None]@self.zi@self.a.T

    def response(self, theta, jacobian=True):
        c = self.c+(self.a*(self.ck*theta))@self.a.T
        y = self.yr+self.w[:, None, None]*c
        v = np.ones((len(self.w), N+1), complex)
        v[:, 1:] = np.linalg.solve(y[:, 1:, 1:], -y[:, 1:, 0, None])[:, :, 0]
        prediction = (y[:, 0, :] * v).sum(1)
        if not jacobian:
            return prediction*self.drive
        branch = -(self.zi@(v@self.a)[:, :, None])[:, :, 0]
        full = np.column_stack([-branch**2, self.w[:, None]*np.diff(v, axis=1)**2,
                                self.w[:, None]*v**2, -self.w[:, None]*branch**2,
                                np.column_stack([-2*self.w*branch[:, i]*branch[:, j]
                                                 for i in range(N-1) for j in range(i+1, N)])])
        return prediction*self.drive, full*self.drive[:, None]


def fit(network, observation, per_bucket):
    theta = np.zeros(N); trace = []
    for iteration in range(10):
        prediction, sensitivity = network.response(theta)
        residual = observation-prediction
        if np.linalg.norm(residual)/max(np.linalg.norm(observation), 1e-30) < 1e-8:
            break
        se, dh, scores, selected, _ = mdi(sensitivity, residual, per_bucket)
        position = int(np.argmax(scores[N:2*N])); column = se[:, N+position]
        change = float(np.vdot(column, dh).real/np.vdot(column, column).real)/network.ck[position]
        old = float(np.vdot(residual, residual).real)
        accepted = False
        for scale in (1., .5, .25, .1, .03, .01):
            candidate = theta.copy(); candidate[position] = np.clip(theta[position]+scale*change, -.3, .3)
            error = observation-network.response(candidate, False)
            new = float(np.vdot(error, error).real)
            if new < old:
                accepted = True; break
        trace.append(dict(iteration=iteration+1, position=position+1, score=float(scores[N+position]),
                          selected_rows=selected.tolist(), duplicate_rows=int(len(selected)-len(np.unique(selected))),
                          proposed_relative_change=change, step_scale=scale, accepted=accepted,
                          residual_before=old, residual_after=new))
        if not accepted:
            break
        moved = np.linalg.norm(candidate-theta); theta = candidate
        if moved < 1e-8:
            break
    prediction = network.response(theta, False)
    return theta, trace, float(np.linalg.norm(observation-prediction)/max(np.linalg.norm(observation), 1e-30))


def parity(data, network):
    prediction, sensitivity = network.response(np.zeros(N))
    relative = lambda x, y: float(np.linalg.norm(x-y)/max(np.linalg.norm(y), 1e-30))
    response_error = relative(prediction, data['y'].ravel())
    groups = {'R': slice(0, N), 'Ck': slice(N, 2*N), 'Cg': slice(2*N, 3*N+1),
              'L': slice(3*N+1, 4*N+1), 'M': slice(4*N+1, None)}
    jacobian_errors = {name: relative(sensitivity[:, indices], data['Sensi'][:, indices])
                       for name, indices in groups.items()}
    assert response_error < 1e-8 and max(jacobian_errors.values()) < 1e-8
    score_errors, selected_rows = [], []
    for k in (1, 2, 3):
        se, dh, scores, selected, critical = mdi(sensitivity, data['DH'].ravel(), k)
        assert np.array_equal(critical+1, data['CritNum'].ravel())
        assert relative(se, data['se'][k-1, 0]) < 1e-9
        assert relative(dh, data['DH0'][k-1, 0].ravel()) < 1e-9
        score_errors.append(float(np.max(abs(scores-data['MDIseDH0'][:, k-1]))))
        selected_rows.append(selected.tolist())
    assert max(score_errors) < 1e-9
    se, dh, scores, _, _ = mdi(sensitivity, data['DH'].ravel(), 1)
    chosen = N+int(np.argmax(scores[N:2*N]))
    assert chosen+1 == int(data['chosen'].item())
    local = float(np.vdot(se[:, chosen], dh).real/np.vdot(se[:, chosen], se[:, chosen]).real)
    local_error = abs(local-float(data['Dd'][chosen, 0]))/max(abs(float(data['Dd'][chosen, 0])), 1e-30)
    assert local_error < 1e-8
    sns = np.sum(abs(sensitivity*network.parameters[None]/prediction[:, None]), axis=0)
    sns_error = relative(sns, data['NormSensiSum'].ravel())
    synth_error = relative(data['MDIseDH0']*sns[:, None], data['SynthPara'])
    assert max(sns_error, synth_error) < 1e-8
    fd = []
    for index in range(N):
        shift = np.eye(N)[index]*1e-5
        derivative = (network.response(shift, False)-network.response(-shift, False))/2e-5
        fd.append(relative(derivative, sensitivity[:, N+index]*network.ck[index]))
    assert max(fd) < 1e-5
    return dict(response_relative_error=response_error, jacobian_family_relative_errors=jacobian_errors,
                mdi_max_absolute_error=max(score_errors), local_update_relative_error=local_error,
                sns_relative_error=sns_error, synthesis_relative_error=synth_error,
                fd_max_relative_error=max(fd), native_selected_parameter_1based=chosen+1,
                selected_rows_by_bucket=selected_rows)


def main(fixture_path, output):
    tic = time.perf_counter(); output.mkdir(exist_ok=True)
    data = loadmat(fixture_path)
    source_name = str(data['selected_source'].ravel()[0])
    names = ['MatrGenForDPA.m', 'Trans.m', 'SimulForDPA.m', 'MDIFreMulti.m', 'seDH0.m',
             'ParaSecDete.m', 'LocalParaManual.m', 'GenInvMat.m', source_name]
    hashes = {name: hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in names}
    assert all(np.linalg.eigvalsh(data[key]).min() > 0 for key in ('R', 'C', 'L'))
    sweep = Network(data, data['Freq'].ravel(), np.ones(len(data['Freq'])), 'sweep_ODPA', 1e-6)
    checks = parity(data, sweep)
    spec = importlib.util.spec_from_file_location('bridge', ROOT.parent/'experiment51_ren_pwm_modal_bridge_20261015/run.py')
    bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
    pwm = Network(data, bridge.ACTIVE*bridge.FSW, 2*bridge.VP[0, bridge.ACTIVE],
                  'pwm_same_ODPA_boundary', bridge.SIGMA/np.sqrt(2*bridge.N))
    paths = {}; trials = []
    for network in (sweep, pwm):
        for bucket in (1, 3):
            group = []
            for position in range(N):
                for sign in (-1, 1):
                    truth = np.zeros(N); truth[position] = .13*sign
                    clean, sensitivity = network.response(truth)
                    initial, healthy_sensitivity = network.response(np.zeros(N))
                    for repeat in (-1, 0, 1):
                        seed = 530000+100*position+10*(sign+1)+max(repeat, 0)
                        rng = np.random.default_rng(seed)
                        obs = clean if repeat == -1 else clean+network.sigma*(rng.normal(size=len(clean))+1j*rng.normal(size=len(clean)))
                        _, _, rank_scores, _, _ = mdi(healthy_sensitivity, obs-initial, bucket)
                        rank_order = np.argsort(-rank_scores[N:2*N], kind='stable')
                        true_initial_rank = int(np.flatnonzero(rank_order == position)[0]+1)
                        estimate, trace, residual = fit(network, obs, bucket)
                        dominant = int(np.argmax(abs(estimate))) if np.max(abs(estimate)) > 1e-8 else -1
                        row = dict(path=network.name, per_bucket=bucket, position=position+1, amplitude=.13*sign,
                                   noisy=repeat != -1, seed=seed if repeat != -1 else None,
                                   estimate=estimate.tolist(), dominant_position=dominant+1,
                                   dominant_correct=dominant == position,
                                   exact_support_correct=bool(np.array_equal(np.flatnonzero(abs(estimate) > .005), [position])),
                                   true_initial_mdi_rank=true_initial_rank, relative_port_residual=residual,
                                   parameter_rmse=float(np.sqrt(np.mean((estimate-truth)**2))),
                                   changed_positions=[int(i+1) for i in np.flatnonzero(abs(estimate) > .005)], trace=trace)
                        trials.append(row); group.append(row)
            summary = {}
            for noisy in (False, True):
                subset = [row for row in group if row['noisy'] == noisy]
                summary['noisy' if noisy else 'noiseless'] = dict(cases=len(subset),
                    dominant_correct=sum(row['dominant_correct'] for row in subset),
                    exact_support_correct=sum(row['exact_support_correct'] for row in subset),
                    mean_parameter_rmse=float(np.mean([row['parameter_rmse'] for row in subset])),
                    mean_relative_port_residual=float(np.mean([row['relative_port_residual'] for row in subset])),
                    initial_true_rank1=sum(row['true_initial_mdi_rank'] == 1 for row in subset))
            paths[f'{network.name}_bucket{bucket}'] = summary
            print(network.name, 'per_bucket', bucket, json.dumps(summary), flush=True)
    assert all(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == value for name, value in hashes.items())
    passport = dict(selected_source=source_name, source_hashes=hashes, nominal_full_parameters=data['full_parameters'].ravel().tolist(),
                    R=data['R'].tolist(), C=data['C'].tolist(), L=data['L'].tolist(), A=data['A'].tolist(),
                    candidate_minima=data['candidate_minima'].tolist(),
                    candidate_checked=[True, source_name.startswith('GA最优')],
                    fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest())
    report = dict(experiment='EXP-053', status='completed', verification_status='ORIGINAL_HELPER_PARITY_ONLY',
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checks=checks, paths=paths, trials=trials,
                  not_manual_trajectory_reproduction=True, not_loaded_online_validation=True,
                  gnn_trained=False, oed_run=False, runtime_seconds=time.perf_counter()-tic)
    (output/'nominal_passport.json').write_text(json.dumps(passport, indent=2), encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('OUTPUT_DIRECTORY', output, 'seconds', report['runtime_seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.fixture, args.output)
