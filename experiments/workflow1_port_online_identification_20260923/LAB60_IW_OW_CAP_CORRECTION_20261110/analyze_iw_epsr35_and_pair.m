% Validate material-aware IW and form a clearly labeled IW+OW diagnostic sum.
lab_dir = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB60_IW_OW_CAP_CORRECTION_20261110';
wf_dir = fileparts(lab_dir);
V = readmatrix(fullfile(lab_dir, 'IW_EPSR35_source_sweep_terminal_voltage_V.csv'));
Q = readmatrix(fullfile(lab_dir, 'IW_EPSR35_source_sweep_terminal_charge_C.csv'));
W = readmatrix(fullfile(lab_dir, 'IW_EPSR35_source_sweep_field_energy_J.csv'));
assert(isequal(size(V), [56 56]) && isequal(size(Q), [56 56]) && isequal(size(W), [56 1]));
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

old_raw = readmatrix(fullfile(wf_dir, 'LAB28_MAXWELL_C_20261019.csv'));
if isequal(size(old_raw), [56 57])
    C0 = old_raw(:, 2:end);
else
    C0 = old_raw(2:end, 2:end);
end
delta = C - C0;
writematrix(C, fullfile(lab_dir, 'IW_EPSR35_MAXWELL_C_56x56.csv'));
writematrix(delta, fullfile(lab_dir, 'IW_EPSR35_MINUS_VACUUM_C_56x56.csv'));

C_ow = readmatrix(fullfile(lab_dir, 'OW_EPSR35_MAXWELL_C_56x56.csv'));
C_sum = C + C_ow;
sum_e = eig((C_sum + C_sum.') / 2);
writematrix(C_sum, fullfile(lab_dir, 'IW_PLUS_OW_EPSR35_NAIVE_SUM_CANDIDATE_56x56.csv'));

s = struct();
s.status = 'completed';
s.matrix_size = [56 56];
s.source_model = 'IW_56turn_charge_sweep_epsr35_corrected.mph';
s.insulation_relative_permittivity = 3.5;
s.insulation_domains = 56;
s.input_voltage_condition_2 = cond(V);
s.input_charge_offdiagonal_max_abs_C = max(abs(Q(mask)));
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
s.relative_frobenius_change_from_vacuum = norm(delta, 'fro') / norm(C0, 'fro');
s.max_abs_entry_change_pF = max(abs(delta), [], 'all') * 1e12;
s.mean_diagonal_ratio_to_vacuum = mean(diag(C) ./ diag(C0));
s.pass_numerical_matrix_checks = q_reconstruction < 1e-9 && symmetry < 1e-6 ...
    && min(e) > 0 && max(off) < max(d) * 1e-6 && max(energy_rel) < 1e-6;
s.iw_plus_ow_epsr35_candidate = struct( ...
    'file', 'IW_PLUS_OW_EPSR35_NAIVE_SUM_CANDIDATE_56x56.csv', ...
    'min_eigenvalue_pF', min(sum_e) * 1e12, ...
    'symmetry_relative_frobenius', norm(C_sum - C_sum.', 'fro') / norm(C_sum, 'fro'), ...
    'status', 'diagnostic_only_not_full_device_truth', ...
    'reason', 'Terminal order is aligned, but ground boundary sets and geometry partitions differ; additive composition requires a common-potential/reference validation.');
json = jsonencode(s, PrettyPrint=true);
fid = fopen(fullfile(lab_dir, 'IW_EPSR35_VALIDATION_SUMMARY.json'), 'w');
fprintf(fid, '%s\n', json);
fclose(fid);
fprintf('%s\n', json);
