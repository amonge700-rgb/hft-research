% Extract all 56 independent coil-voltage responses from the IW COMSOL model.
% The .mph file is never saved. Each completed column is checkpointed.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
mphstart(62064);
import com.comsol.model.util.*
tags = cell(ModelUtil.tags);
if any(strcmp(tags, 'wf1_basis_probe'))
    ModelUtil.remove('wf1_basis_probe');
end
model = ModelUtil.model('model1');
out = 'D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB30_MF_Z56_PARTIAL_20261020.mat';
freq = str2double(char(model.study('std1').feature('freq').getString('plist')));
assert(isfinite(freq) && freq > 0);
if isfile(out)
    saved = load(out, 'Z', 'done', 'freq');
    assert(saved.freq == freq && isequal(size(saved.Z), [56, 56]));
    Z = saved.Z;
    done = saved.done;
else
    Z = complex(nan(56, 56));
    done = 0;
end
expr = arrayfun(@(k)sprintf('mf.VCoil_%d', k), 1:56, 'UniformOutput', false);
for k = 1:56
    model.component('comp1').physics('mf').feature(sprintf('coil%d', k)).set('ICoil', '0[A]');
end
fprintf('WF1_SWEEP_START freq_Hz=%.0f completed=%d\n', freq, done);
for j = (done + 1):56
    model.component('comp1').physics('mf').feature(sprintf('coil%d', j)).set('ICoil', '1[A]');
    tic;
    model.study('std1').run;
    values = cell(1, 56);
    [values{:}] = mphglobal(model, expr, 'dataset', 'dset1');
    Z(:, j) = cellfun(@(x)x(1), values(:));
    assert(all(isfinite(real(Z(:, j)))) && all(isfinite(imag(Z(:, j)))));
    done = j;
    save(out, 'Z', 'done', 'freq', '-v7');
    fprintf('WF1_COLUMN %02d seconds=%.3f Zjj=%+.9g%+.9gi\n', j, toc, real(Z(j,j)), imag(Z(j,j)));
    model.component('comp1').physics('mf').feature(sprintf('coil%d', j)).set('ICoil', '0[A]');
end
fprintf('WF1_SWEEP_COMPLETE\n');
