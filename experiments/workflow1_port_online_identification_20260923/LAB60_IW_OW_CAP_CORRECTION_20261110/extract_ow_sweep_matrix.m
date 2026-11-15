% Extract all 56 terminal variables from the completed OW source sweep.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
lab_dir = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110';
corrected_mph = fullfile(lab_dir, 'OW_56turn_charge_sweep_corrected.mph');
status_file = fullfile(lab_dir, 'ow_extract_status.txt');

try
    mphstart(62064);
    model = mphload(corrected_mph, 'ow_charge_sweep_extract');
    V = zeros(56, 56);
    Q = zeros(56, 56);
    for k = 1:56
        V(:, k) = mphglobal(model, sprintf('es.V0_%d', k), 'dataset', 'dset2');
        Q(:, k) = mphglobal(model, sprintf('es.Q0_%d', k), 'dataset', 'dset2');
    end
    W = mphglobal(model, 'es.intWe', 'dataset', 'dset2');
    writematrix(V, fullfile(lab_dir, 'OW_source_sweep_terminal_voltage_V.csv'));
    writematrix(Q, fullfile(lab_dir, 'OW_source_sweep_terminal_charge_C.csv'));
    writematrix(W, fullfile(lab_dir, 'OW_source_sweep_field_energy_J.csv'));
    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=completed\ncompleted=%s\nV_rows=%d\nV_cols=%d\nQ_rows=%d\nQ_cols=%d\nW_rows=%d\n', ...
        datestr(now, 30), size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1));
    fclose(fid);
    fprintf('OW_EXTRACT_DONE V=%dx%d Q=%dx%d W=%dx%d\n', ...
        size(V, 1), size(V, 2), size(Q, 1), size(Q, 2), size(W, 1), size(W, 2));
catch ME
    fid = fopen(status_file, 'w');
    fprintf(fid, 'status=failed\nfailed=%s\nidentifier=%s\nmessage=%s\n', ...
        datestr(now, 30), ME.identifier, ME.message);
    fclose(fid);
    rethrow(ME);
end
