% Finalize unmodified COMSOL 100 kHz coil-response data after all 56 solves.
base = 'D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\';
s = load([base 'LAB30_MF_Z56_PARTIAL_20261020.mat'], 'Z', 'done', 'freq');
assert(s.done == 56 && isequal(size(s.Z), [56 56]));
assert(all(isfinite(s.Z), 'all'));
Z = s.Z;
R = real(Z);                    % ohm at exactly the COMSOL study frequency
L = imag(Z)/(2*pi*s.freq);    % henry at exactly the COMSOL study frequency
Lsym = (L + L.')/2;
Rsym = (R + R.')/2;
u1 = [ones(28,1); zeros(28,1)];
u2 = [zeros(28,1); ones(28,1)];
a = struct();
a.frequency_Hz = s.freq;
a.completed_columns = s.done;
a.Z_reciprocity_relative = norm(Z-Z.', 'fro')/norm(Z, 'fro');
a.L_reciprocity_relative = norm(L-L.', 'fro')/norm(L, 'fro');
a.R_reciprocity_relative = norm(R-R.', 'fro')/norm(R, 'fro');
a.L_min_eigen_H = min(eig(Lsym));
a.R_min_eigen_ohm = min(eig(Rsym));
a.L_primary_series_H = u1.'*Lsym*u1;
a.L_secondary_series_H = u2.'*Lsym*u2;
a.L_mutual_series_H = u1.'*Lsym*u2;
a.k_series = a.L_mutual_series_H/sqrt(a.L_primary_series_H*a.L_secondary_series_H);
a.pass_matrix_gate = a.Z_reciprocity_relative < 1e-5 && a.L_min_eigen_H > 0 && a.R_min_eigen_ohm >= -1e-8;
writematrix(L, [base 'LAB30_L56_100KHZ_20261020.csv']);
writematrix(R, [base 'LAB30_R56_100KHZ_20261020.csv']);
fid = fopen([base 'LAB30_MF_AUDIT_20261020.json'], 'w');
assert(fid > 0);
fprintf(fid, '%s', jsonencode(a));
fclose(fid);
fprintf('WF1_FINAL_AUDIT %s\n', jsonencode(a));
