% Correct the OW electrostatic study on a copy and run the 56-source sweep.
% The source MPH is read-only by convention; all outputs stay in LAB60.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');

% The ASCII junction avoids the legacy MATLAB process's Unicode-path failure.
lab_dir = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110';
source_mph = fullfile(lab_dir, 'OW_source_original.mph');
corrected_mph = fullfile(lab_dir, 'OW_56turn_charge_sweep_corrected.mph');
status_file = fullfile(lab_dir, 'ow_sweep_status.txt');

fid = fopen(status_file, 'w');
fprintf(fid, 'status=started\nstarted=%s\nsource=%s\n', ...
    datestr(now, 30), source_mph);
fclose(fid);

try
    mphstart(62064);
    model = mphload(source_mph, 'ow_charge_sweep');

    % Match the known-good IW extraction configuration.
    model.component('comp1').physics('mf').active(false);
    model.component('comp1').physics('es').active(true);
    model.component('comp1').physics('es').feature('term1').set('TerminalType', 'Charge');

    % Replace the incorrect ordinary stationary study with a source sweep.
    try
        model.sol.remove('sol2');
    catch
    end
    try
        model.study('std2').feature.remove('stat');
    catch
    end
    try
        model.study('std2').feature.remove('stssw');
    catch
    end
    model.study('std2').create('stssw', 'StationarySourceSweep');
    model.study('std2').feature('stssw').set('solnum', 'auto');
    model.study('std2').feature('stssw').set('notsolnum', 'auto');
    model.study('std2').feature('stssw').set('outputmap', {});
    model.study('std2').feature('stssw').set('ngenAUX', '1');
    model.study('std2').feature('stssw').set('goalngenAUX', '1');
    model.study('std2').feature('stssw').setSolveFor('/physics/mf', false);
    model.study('std2').feature('stssw').setSolveFor('/physics/es', true);
    model.study('std2').createAutoSequences('all');

    % Save the corrected configuration before the potentially long solve.
    mphsave(model, corrected_mph);
    fprintf('OW_SWEEP_CONFIG_SAVED %s\n', corrected_mph);
    fprintf('OW_SWEEP_SOLVE_START\n');
    solve_clock = tic;
    model.sol('sol2').runAll();
    solve_seconds = toc(solve_clock);
    fprintf('OW_SWEEP_SOLVE_SECONDS %.6f\n', solve_seconds);
    mphsave(model, corrected_mph);

    v_expr = cell(1, 56);
    q_expr = cell(1, 56);
    for k = 1:56
        v_expr{k} = sprintf('es.V0_%d', k);
        q_expr{k} = sprintf('es.Q0_%d', k);
    end
    V = zeros(56, 56);
    Q = zeros(56, 56);
    for k = 1:56
        V(:, k) = mphglobal(model, v_expr{k}, 'dataset', 'dset2');
        Q(:, k) = mphglobal(model, q_expr{k}, 'dataset', 'dset2');
    end
    W = mphglobal(model, 'es.intWe', 'dataset', 'dset2');

    writematrix(V, fullfile(lab_dir, 'OW_source_sweep_terminal_voltage_V.csv'));
    writematrix(Q, fullfile(lab_dir, 'OW_source_sweep_terminal_charge_C.csv'));
    writematrix(W, fullfile(lab_dir, 'OW_source_sweep_field_energy_J.csv'));

    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=completed\ncompleted=%s\nsolve_seconds=%.9g\n', ...
        datestr(now, 30), solve_seconds);
    fprintf(fid, 'V_rows=%d\nV_cols=%d\nQ_rows=%d\nQ_cols=%d\nW_rows=%d\n', ...
        size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1));
    fclose(fid);
    fprintf('OW_SWEEP_DONE V=%dx%d Q=%dx%d W=%dx%d\n', ...
        size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1), size(W, 2));
catch ME
    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=failed\nfailed=%s\nidentifier=%s\nmessage=%s\n', ...
        datestr(now, 30), ME.identifier, ME.message);
    fclose(fid);
    fprintf(2, 'OW_SWEEP_FAILED %s: %s\n', ME.identifier, ME.message);
    rethrow(ME);
end
