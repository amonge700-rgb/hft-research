% One isolated coil excitation in an in-memory COMSOL copy; never save .mph.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
mphstart(62064);
model = mphload('D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB30_IW_MF_READONLY_COPY_20261020.mph', 'wf1_basis_probe');
for k = 1:56
    model.component('comp1').physics('mf').feature(sprintf('coil%d', k)).set('ICoil', '0[A]');
end
model.component('comp1').physics('mf').feature('coil1').set('ICoil', '1[A]');
fprintf('WF1_BASIS_SOLVE_START\n');
tic;
model.study('std1').run;
fprintf('WF1_BASIS_SOLVE_SECONDS %.6f\n', toc);
for k = [1 2 29 56]
    expr = sprintf('mf.VCoil_%d', k);
    value = mphglobal(model, expr, 'dataset', 'dset1');
    fprintf('WF1_%s %.17g %+.17gi\n', expr, real(value), imag(value));
end
fprintf('WF1_BASIS_SOLVE_DONE\n');
