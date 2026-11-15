root = fileparts(mfilename('fullpath'));
load(fullfile(root, 'tps_probe_80us.mat'), 'gates_p', 'gates_s');
assert(isstruct(gates_p) && isstruct(gates_s));
gp = gates_p.signals.values;
gs = gates_s.signals.values;
assert(size(gp,2) == 4 && size(gs,2) == 4);
assert(size(gp,1) == numel(gates_p.time));
assert(size(gs,1) == numel(gates_s.time));
writematrix([gates_p.time(:) gp], fullfile(root, 'tps_gate_primary.csv'));
writematrix([gates_s.time(:) gs], fullfile(root, 'tps_gate_secondary.csv'));
fprintf('WF1_LAB47_GATES_OK nP=%d nS=%d maxP=%g maxS=%g\n', ...
    size(gp,1), size(gs,1), max(gp(:)), max(gs(:)));
