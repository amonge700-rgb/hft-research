% Recover and validate the OW 56-terminal Maxwell capacitance matrix.
lab_dir = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110';
wf_dir = fileparts(lab_dir);
V = readmatrix(fullfile(lab_dir, 'OW_source_sweep_terminal_voltage_V.csv'));
Q = readmatrix(fullfile(lab_dir, 'OW_source_sweep_terminal_charge_C.csv'));
W = readmatrix(fullfile(lab_dir, 'OW_source_sweep_field_energy_J.csv'));
assert(isequal(size(V), [56 56]));
assert(isequal(size(Q), [56 56]));
assert(isequal(size(W), [56 1]));

% Each source case is a row: Q_row = V_row * C.'.
C = (V \ Q).';
Cs = (C + C.') / 2;
e = eig(Cs);
d = diag(C);
mask = ~eye(56);
off = C(mask);
row_sum = sum(C, 2);
q_energy = 0.5 * sum(V .* Q, 2);
energy_rel = abs(W - q_energy) ./ max(abs(W), realmin);
q_reconstruction = norm(Q - V * C.', 'fro') / norm(Q, 'fro');
symmetry = norm(C - C.', 'fro') / norm(C, 'fro');

writematrix(C, fullfile(lab_dir, 'OW_MAXWELL_C_56x56.csv'));
iw_raw = readmatrix(fullfile(wf_dir, 'LAB28_MAXWELL_C_20261019.csv'));
if isequal(size(iw_raw), [56 57])
    C_iw = iw_raw(:, 2:end);
elseif isequal(size(iw_raw), [57 57])
    C_iw = iw_raw(2:end, 2:end);
else
    error('Unexpected IW CSV size: %dx%d', size(iw_raw, 1), size(iw_raw, 2));
end
assert(isequal(size(C_iw), [56 56]));
C_sum = C_iw + C;
sum_e = eig((C_sum + C_sum.') / 2);
writematrix(C_sum, fullfile(lab_dir, 'IW_PLUS_OW_NAIVE_SUM_CANDIDATE_56x56.csv'));

s = struct();
s.status = 'completed';
s.matrix_size = [56 56];
s.source_model = 'OW_56turn_charge_sweep_corrected.mph';
s.study = 'std2 / StationarySourceSweep';
s.physics = struct('mf_active', false, 'es_active', true, 'term1_type', 'Charge');
s.method = 'C = (V_rows \\ Q_rows).T; exported matrix is not symmetrized';
s.orientation = 'row=terminal charge i; column=terminal voltage j; Q=C V';
s.input_voltage_condition_2 = cond(V);
s.input_charge_offdiagonal_max_abs_C = max(abs(Q(mask)));
s.input_charge_diagonal_mean_C = mean(diag(Q));
s.input_charge_diagonal_spread_C = range(diag(Q));
s.charge_reconstruction_relative_frobenius = q_reconstruction;
s.capacitance_symmetry_relative_frobenius = symmetry;
s.capacitance_min_diagonal_pF = min(d) * 1e12;
s.capacitance_max_diagonal_pF = max(d) * 1e12;
s.capacitance_min_offdiagonal_pF = min(off) * 1e12;
s.capacitance_max_positive_offdiagonal_pF = max(0, max(off)) * 1e12;
s.capacitance_min_eigenvalue_pF = min(e) * 1e12;
s.capacitance_max_eigenvalue_pF = max(e) * 1e12;
s.row_sum_min_pF = min(row_sum) * 1e12;
s.row_sum_max_pF = max(row_sum) * 1e12;
s.field_vs_charge_energy_max_relative_error = max(energy_rel);
s.field_vs_charge_energy_mean_relative_error = mean(energy_rel);
s.pass_numerical_matrix_checks = q_reconstruction < 1e-9 && symmetry < 1e-6 ...
    && min(e) > 0 && max(off) < max(d) * 1e-6 && max(energy_rel) < 1e-6;
s.naive_iw_plus_ow_candidate = struct( ...
    'file', 'IW_PLUS_OW_NAIVE_SUM_CANDIDATE_56x56.csv', ...
    'min_eigenvalue_pF', min(sum_e) * 1e12, ...
    'symmetry_relative_frobenius', norm(C_sum - C_sum.', 'fro') / norm(C_sum, 'fro'), ...
    'status', 'diagnostic_only_not_full_device_truth', ...
    'reason', 'Ground entity sets and geometry domains differ; device-level composition/scaling has not yet been validated.');

json = jsonencode(s, PrettyPrint=true);
fid = fopen(fullfile(lab_dir, 'OW_CAPACITANCE_VALIDATION_SUMMARY.json'), 'w');
fprintf(fid, '%s\n', json);
fclose(fid);
fprintf('%s\n', json);
