"""Migration interface checks, not a hardware-identification claim."""
from pathlib import Path
import hashlib
import importlib.util
import json
import time
import numpy as np
import mpmath as mp
from scipy.io import loadmat
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
EXP45 = ROOT.parent / 'experiment45_comsol_teacher_validation_20261013'
SOURCE = Path('D:/高频变压器/任富强老师代码/19.09.06.论文第34章相关')
N, FSW, SIGMA = 512, 1e5, .001/np.sqrt(64)


def topology(n):
    a = np.zeros((2*n+2, 2*n)); d = np.zeros_like(a)
    for off, col in ((0, 0), (n+1, n)):
        for k in range(n):
            a[off+k, col+k] = -1; a[off+k+1, col+k] = 1
            d[off+k:off+k+2, col+k] = .5
    return a, d


def solve(a, cnode, z, frequency, ports, vp):
    y = a @ np.linalg.solve(z, a.T) + 2j*np.pi*frequency*cnode
    inner = np.setdiff1d(np.arange(len(y)), ports)
    v = np.zeros(len(y), complex); v[ports] = vp
    v[inner] = np.linalg.solve(y[np.ix_(inner, inner)], -y[np.ix_(inner, ports)] @ vp)
    return v, (y @ v)[ports], -np.linalg.solve(z, a.T @ v)


def ren_matrices(theta):
    a, _ = topology(10); c = np.zeros((22, 22))
    for off, ck in ((0, 13e-12), (11, 26e-12)):
        for k in range(10):
            b = np.zeros(22); b[off+k:off+k+2] = [1, -1]
            c += ck*np.outer(b, b)
        c[off:off+11, off:off+11] += np.diag(np.r_[.5, np.ones(9), .5]*3000e-12)
    position = np.linspace(-1, 1, 11)
    basis = np.exp(-.5*((position[:, None]-np.array([-1, 0, 1]))/.45)**2)
    basis /= basis.sum(1, keepdims=True)
    for k in range(11):
        b = np.zeros(22); b[k] = 1; b[k+11] = -1
        value = 5000e-12*(.5 if k in (0, 10) else 1)*np.exp(basis[k] @ theta[:3])
        c += value*np.outer(b, b)
    l = np.diag(np.repeat([180e-6, 65e-6], 10))*np.exp(theta[3])
    r = np.diag(np.repeat([1.2, .5], 10))*np.exp(theta[4])
    return a, c, l, r


def pwm():
    # shortcut: box-smoothed periodic edges, not a measured switching waveform.
    t = np.arange(N)/N
    primary = 24*np.where(t < .5, 1., -1.)
    secondary = 24*np.where((t-1/12) % 1 < .5, 1., -1.)
    spectrum = np.fft.rfft(np.array([primary, -primary, secondary, -secondary])/2, axis=1)/N
    spectrum *= np.sinc(np.arange(N//2+1)*FSW*40e-9)
    return spectrum


VP = pwm()
ACTIVE = np.flatnonzero((np.linalg.norm(VP, axis=0) > 1e-10) & (np.arange(N//2+1) <= 20))


def response(theta, internal=False):
    a, c, l, r = ren_matrices(theta)
    current = np.zeros((2, N//2+1), complex); node = np.zeros((22, N//2+1), complex)
    for k in ACTIVE:
        f = FSW*k
        v, ip, _ = solve(a, c, r+2j*np.pi*f*l, f, [0, 10, 11, 21], VP[:, k])
        current[:, k] = [(ip[0]-ip[1])/2, (ip[2]-ip[3])/2]; node[:, k] = v
    current *= np.exp(theta[5:, None])
    wave = np.fft.irfft(current*N, n=N, axis=1)
    return (wave, np.fft.irfft(node*N, n=N, axis=1)) if internal else wave


def jacobian(theta, step=1e-4):
    cols = []
    for k in range(7):
        shift = np.eye(7)[k]*step
        cols.append((response(theta+shift)-response(theta-shift))/(2*step*SIGMA))
    return np.stack(cols, axis=-1)


def information(j, target_count=3):
    target, nuisance = j[:, :target_count], j[:, target_count:]
    norm = np.linalg.norm(nuisance, axis=0)
    u, sn, _ = np.linalg.svd(nuisance/np.maximum(norm, 1e-30), full_matrices=False)
    u = u[:, sn > sn[0]*1e-10]
    s = np.linalg.svd(target-u@(u.T@target), compute_uv=False)
    std = float(1/max(s[-1], 1e-30))
    return dict(conditional_singular_values=s.tolist(), weakest_local_std=std,
                practical_rank=int(np.sum(s >= 20)), accept_group=bool(std <= .05))


def estimate(observation, initializer=None):
    # A GNN/MLP supplies only this vector, never extra measurements or a gate bypass.
    initial = np.zeros(7) if initializer is None else np.asarray(initializer, dtype=float)
    if initial.shape != (7,) or not np.isfinite(initial).all():
        raise ValueError('initializer must be a finite seven-coordinate vector')
    result = least_squares(lambda x: ((response(x)-observation)/SIGMA).ravel(),
                           np.clip(initial, -.2, .2), bounds=(-.3, .3), max_nfev=60,
                           xtol=1e-10, ftol=1e-10, gtol=1e-8)
    gate = information(jacobian(result.x).reshape(-1, 7))
    gate['local_accept_group'] = gate['accept_group']
    gate['design_accept_group'] = information(jacobian(np.zeros(7)).reshape(-1, 7))['accept_group']
    gate['accept_group'] = bool(gate['accept_group'] and gate['design_accept_group'] and result.success)
    return result, gate


def check_ren():
    data = loadmat(OUT/'ren_original.mat'); a, c, l, r = ren_matrices(np.zeros(7))
    checks = {key: float(np.linalg.norm(value-data[key])/max(np.linalg.norm(data[key]), 1e-30))
              for key, value in [('A', a), ('C', c), ('L', l), ('R', r)]}
    assert max(checks.values()) < 1e-9
    responses, sensitivities, double_fd = [], [], []
    for i, f in enumerate(data['Freq'].ravel()):
        v, ip, branch = solve(a, c, r+2j*np.pi*f*l, f, [0], [1])
        responses.extend([np.linalg.norm(v-data['U'][i])/np.linalg.norm(v),
                          abs(ip[0]-data['HDPA'][i, 0])/abs(ip[0]),
                          np.linalg.norm(branch-data['I'][i])/np.linalg.norm(branch)])
        b = np.zeros(22); b[5] = 1; b[16] = -1; delta = 1e-13
        plus = solve(a, c+delta*np.outer(b, b), r+2j*np.pi*f*l, f, [0], [1])[1][0]
        minus = solve(a, c-delta*np.outer(b, b), r+2j*np.pi*f*l, f, [0], [1])[1][0]
        analytic = data['SensiCg'][i, 16]
        double_fd.append(float(abs((plus-minus)/(2*delta)-analytic)/max(abs(analytic), 1e-30)))
        # The 1 MHz input derivative is almost zero; avoid subtractive cancellation.
        with mp.workdps(45):
            ma, mc, mb = mp.matrix(a.tolist()), mp.matrix(c.tolist()), mp.matrix(b.tolist())
            w = 2j*mp.pi*float(f)
            yz = ma*mp.diag([1/(float(r[k, k])+w*float(l[k, k])) for k in range(20)])*ma.T
            def input_current(change):
                y = yz+w*(mc+change*mb*mb.T)
                u = mp.matrix([1]+list(mp.lu_solve(y[1:, 1:], -y[1:, 0])))
                return (y*u)[0]
            h = mp.mpf('1e-14')
            derivative = complex((input_current(h)-input_current(-h))/(2*h))
            sensitivities.append(abs(derivative-analytic)/max(abs(analytic), 1e-30))
    assert max(responses) < 1e-9; assert max(sensitivities) < 1e-5
    return dict(matrix_errors=checks, response_max_error=float(max(responses)),
                sensitivity_max_error=float(max(sensitivities)),
                double_precision_fd_errors=double_fd, sensitivity_fd_precision_digits=45)


def check_comsol():
    data = np.load(EXP45/'results/verified_dense_static_teachers.npz')
    zz = np.load(EXP45/'results/single_conductor_Z.npz')
    a, d = topology(4); c = data['C'][0]
    spec = importlib.util.spec_from_file_location('exp45_compare', EXP45/'compare_rlc.py')
    reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
    errors = []
    for f, z in zip(zz['frequencies'], zz['Z']):
        v, ip, _ = solve(a, d@c@d.T, z, f, [0, 4, 5, 9], [0, 1, 0, 0])
        _, vr, _, ir = reference.network(c, data['L'][0], f, z=z)
        errors.append(float(max(np.linalg.norm(v-vr)/np.linalg.norm(vr),
                                np.linalg.norm(ip-ir)/np.linalg.norm(ir))))
    assert max(errors) < 1e-10
    harmonics = np.rint(zz['frequencies']/FSW).astype(int)
    return dict(frequencies_Hz=zz['frequencies'].tolist(), mapping_max_error=max(errors),
                pwm_voltage_norm_at_anchors=np.linalg.norm(VP[:, harmonics], axis=0).tolist(),
                continuous_band_certified=False, perturbed_dynamic_teachers_certified=False)


def main():
    tic = time.perf_counter(); OUT.mkdir(exist_ok=True)
    source_names = ['Yanzheng.m', 'DoubMatrGen.m', 'TransMatrGen.m', 'SimulDPAO.m']
    before = {name: hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in source_names}
    checks = dict(ren=check_ren(), comsol=check_comsol())
    j = jacobian(np.zeros(7)); jhalf = jacobian(np.zeros(7), 5e-5)
    fd = float(np.linalg.norm(j-jhalf)/np.linalg.norm(jhalf)); assert fd < 1e-4
    ft = np.fft.rfft(j, axis=1, norm='ortho'); weights = np.r_[1, np.full(N//2-1, 2), 1]
    gram = np.einsum('cfp,cfq,f->pq', ft.conj(), ft, weights).real
    parseval = float(np.linalg.norm(gram-j.reshape(-1, 7).T@j.reshape(-1, 7))/np.linalg.norm(gram))
    assert parseval < 1e-10
    flat = j.reshape(-1, 7)
    audit = information(flat); trials = []
    reduced_basis = np.array([[1/np.sqrt(2), 0], [0, 1], [1/np.sqrt(2), 0]])
    reduced_audit = information(np.column_stack([flat[:, :3]@reduced_basis, flat[:, 3:]]), 2)
    example = np.array([.04, -.03, -.02, .01, -.01, .001, -.001])
    mirrored = example.copy(); mirrored[:3] = example[:3][::-1]
    mirror_error = float(np.linalg.norm(response(example)-response(mirrored))/np.linalg.norm(response(example)))
    assert mirror_error < 1e-10
    for seed in range(12):
        rng = np.random.default_rng(51000+seed)
        truth = np.r_[rng.uniform(-.08, .08, 3), rng.uniform(-.04, .04, 2), rng.uniform(-.002, .002, 2)]
        clean, internal = response(truth, True)
        observation = clean+rng.normal(0, SIGMA, clean.shape)
        fit, gate = estimate(observation); prediction, inside = response(fit.x, True)
        nominal_inside = response(np.zeros(7), True)[1]
        trials.append(dict(seed=51000+seed, truth=truth.tolist(), diagnostic_fit=fit.x.tolist(),
                           accepted=gate['accept_group'], local_gate_only=gate['local_accept_group'],
                           optimizer_success=bool(fit.success), evaluations=int(fit.nfev),
                           port_noise_wrms=float(np.sqrt(np.mean(((prediction-observation)/SIGMA)**2))),
                           target_rmse=float(np.sqrt(np.mean((fit.x[:3]-truth[:3])**2))),
                           nominal_target_rmse=float(np.sqrt(np.mean(truth[:3]**2))),
                           internal_voltage_nrmse=float(np.linalg.norm(inside-internal)/np.linalg.norm(internal)),
                           nominal_internal_voltage_nrmse=float(np.linalg.norm(nominal_inside-internal)/np.linalg.norm(internal))))
        print('trial', seed, 'accepted', gate['accept_group'], flush=True)
    assert all(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == value for name, value in before.items())
    report = dict(experiment='EXP-051', verification_status='VERIFIED_INTERFACE_ONLY', source_hashes=before,
                  checks=checks, fd_relative_error=fd, parseval_relative_error=parseval,
                  pwm_active_harmonics=ACTIVE.tolist(), nominal_information=audit,
                  symmetric_two_coordinate_information=reduced_audit, symmetric_two_coordinate_basis=reduced_basis.tolist(),
                  mirror_counterexample=dict(theta=example.tolist(), mirrored_theta=mirrored.tolist(),
                                             port_relative_error=mirror_error), trials=trials,
                  trial_summary={key: float(np.mean([row[key] for row in trials])) for key in
                                 ['accepted', 'local_gate_only', 'optimizer_success', 'target_rmse', 'nominal_target_rmse',
                                  'internal_voltage_nrmse', 'nominal_internal_voltage_nrmse', 'port_noise_wrms']},
                  gnn_trained=False, hardware_validated=False, runtime_seconds=time.perf_counter()-tic)
    (OUT/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['trial_summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
