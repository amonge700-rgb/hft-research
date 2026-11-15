% Recompute the IW 56-source matrix with insulation epsilon_r = 3.5 active.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
lab_dir = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110';
source_mph = fullfile(lab_dir, 'IW_source_original.mph');
output_mph = fullfile(lab_dir, 'IW_56turn_charge_sweep_epsr35_corrected.mph');
status_file = fullfile(lab_dir, 'iw_dielectric_sweep_status.txt');
insulation_domains = [4:31, 62:87];

try
    mphstart(62064);
    model = mphload(source_mph, 'iw_epsr35_sweep');
    % Make the dielectric assignment explicit and reproducible.  Do not rely
    % on the material state embedded in the source MPH file.
    model.component('comp1').material('mat4').propertyGroup('def').set('relpermittivity', {'3.5'});
    model.component('comp1').material('mat4').selection().set(insulation_domains);
    model.component('comp1').physics('mf').active(false);
    model.component('comp1').physics('es').active(true);
    model.component('comp1').physics('es').feature('term1').set('TerminalType', 'Charge');
    try
        model.component('comp1').physics('es').feature.remove('ccs1');
    catch
    end
    model.component('comp1').physics('es').create('ccs1', 'ChargeConservationSolid', 2);
    model.component('comp1').physics('es').feature('ccs1').label('Insulation epsr=3.5');
    model.component('comp1').physics('es').feature('ccs1').selection().set(insulation_domains);
    model.study('std2').feature('stssw').setSolveFor('/physics/mf', false);
    model.study('std2').feature('stssw').setSolveFor('/physics/es', true);
    mphsave(model, output_mph);
    fprintf('IW_DIELECTRIC_CONFIG_SAVED\n');
    solve_clock = tic;
    model.sol('sol2').runAll();
    solve_seconds = toc(solve_clock);
    mphsave(model, output_mph);

    V = zeros(56, 56);
    Q = zeros(56, 56);
    for k = 1:56
        V(:, k) = mphglobal(model, sprintf('es.V0_%d', k), 'dataset', 'dset2');
        Q(:, k) = mphglobal(model, sprintf('es.Q0_%d', k), 'dataset', 'dset2');
    end
    W = mphglobal(model, 'es.intWe', 'dataset', 'dset2');
    writematrix(V, fullfile(lab_dir, 'IW_EPSR35_source_sweep_terminal_voltage_V.csv'));
    writematrix(Q, fullfile(lab_dir, 'IW_EPSR35_source_sweep_terminal_charge_C.csv'));
    writematrix(W, fullfile(lab_dir, 'IW_EPSR35_source_sweep_field_energy_J.csv'));
    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=completed\ncompleted=%s\nsolve_seconds=%.9g\ninsulation_domains=56\nV_rows=%d\nV_cols=%d\nQ_rows=%d\nQ_cols=%d\nW_rows=%d\n', ...
        datestr(now, 30), solve_seconds, size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1));
    fclose(fid);
    fprintf('IW_DIELECTRIC_DONE seconds=%.6f V=%dx%d Q=%dx%d W=%dx%d\n', ...
        solve_seconds, size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1), size(W, 2));
catch ME
    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=failed\nfailed=%s\nidentifier=%s\nmessage=%s\n', ...
        datestr(now, 30), ME.identifier, ME.message);
    fclose(fid);
    fprintf(2, 'IW_DIELECTRIC_FAILED %s: %s\n', ME.identifier, ME.message);
    rethrow(ME);
end
