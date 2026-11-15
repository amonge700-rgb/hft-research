function run_final_config(cfg)
% LAB67: high-resolution closed-loop teacher for final classic-three-C gate.
assert(isscalar(cfg) && cfg >= 1 && cfg <= 8 && cfg == floor(cfg));
lab_dir = fileparts(mfilename('fullpath'));
design = readtable(fullfile(lab_dir, 'DESIGN.csv'));
row = design(design.config_id == cfg, :);
assert(height(row) == 1);

model_dir = 'D:\高频变压器\wf1_classic_3c_closedloop_20261022\model';
source_model = fullfile(model_dir, 'DAB_PowerCircuit.slx');
before = dir(source_model);
cd(model_dir); addpath(model_dir, '-begin');
run(fullfile(model_dir, 'DAB_DesignSheet.mlx'));
Fsw = row.Fsw_Hz; Tsw = 1/Fsw; Tlpf = 1/(2*pi*Fsw/10); %#ok<NASGU>
load_system('FullBridge'); load_system('GateDriver'); load_system('PulseGenerator');
load_system('DAB_PowerCircuit');
mdl = 'DualActiveBridgePlant_CurrentCnt'; load_system(mdl);
assert(strcmp(which('DAB_PowerCircuit.slx'), source_model));

truth_pF = [351.30574535813884, 21.62071270865254, 80.92171476439457];
requested_L = row.leakage_L_uH * 1e-6;
set_param('DAB_PowerCircuit/Ll1', 'l', sprintf('%.17g', requested_L));
set_param('DAB_PowerCircuit/WF1_Cp', 'c', sprintf('%.17g', truth_pF(1)*1e-12));
set_param('DAB_PowerCircuit/WF1_Cs', 'c', sprintf('%.17g', truth_pF(2)*1e-12));
set_param('DAB_PowerCircuit/WF1_Cps', 'c', sprintf('%.17g', truth_pF(3)*1e-12));
set_param([mdl '/Sine Wave'], 'Amplitude', sprintf('%.17g', row.amplitude_A), ...
    'Phase', sprintf('%.17g', row.phase_rad), 'Bias', '0');

dt = 1e-9; stop_s = 80e-6;
solver_block = [mdl sprintf('/Solver\nConfiguration')];
set_param(solver_block, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', num2str(dt, 17));
set_param(mdl, 'Solver', 'ode15s', 'MinStep', 'auto', ...
    'MaxStep', num2str(dt, 17), 'RelTol', '1e-3', ...
    'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');

fprintf('LAB67_START id=%02d dt_ns=1 L_uH=%.9g amp=%.9g phase=%.9g\n', ...
    cfg, row.leakage_L_uH, row.amplitude_A, row.phase_rad);
out = sim(mdl, 'StopTime', num2str(stop_s, 17));
assert(~isempty(out.tout) && out.tout(end) >= stop_s-1e-12);
s = out.simlog.DAB_PowerCircuit;
p = s.Vpinv.Voltage_Sensor.V.series;
q = s.Vsinv.Voltage_Sensor.V.series;
x = s.WF1_Vps.Voltage_Sensor.V.series;
a = s.CurrentSensor1.Current_Sensor.I.series;
b = s.WF1_Is_port.Current_Sensor.I.series;
t = (45e-6:dt:80e-6).';
data = [t interp_unique(p.time,p.values('V'),t) ...
    interp_unique(q.time,q.values('V'),t) ...
    interp_unique(x.time,x.values('V'),t) ...
    interp_unique(a.time,a.values('A'),t) ...
    interp_unique(b.time,b.values('A'),t)];
assert(isequal(size(data), [35001 6]) && all(isfinite(data(:))));
id = sprintf('config_%02d', cfg);
writematrix(data, fullfile(lab_dir, [id '.csv']));
record = struct('id', id, 'config_id', cfg, 'split', char(string(row.split)), ...
    'truth_pF', truth_pF, 'requested_leakage_L_H', requested_L, ...
    'Fsw_Hz', Fsw, 'amplitude_A', row.amplitude_A, ...
    'phase_rad', row.phase_rad, 'sample_dt_s', dt, ...
    'rows', 35001, 'csv', [id '.csv']);
fid = fopen(fullfile(lab_dir, [id '.json']), 'w'); assert(fid > 0);
fprintf(fid, '%s\n', jsonencode(record)); fclose(fid);
after = dir(source_model);
assert(before.bytes == after.bytes && before.datenum == after.datenum);
fprintf('LAB67_OK id=%02d rows=35001\n', cfg);
bdclose('all');
end

function y = interp_unique(t, x, tgrid)
[tu, idx] = unique(t(:), 'last'); xu = x(idx);
assert(numel(tu) > 2 && all(diff(tu) > 0));
y = interp1(tu, xu, tgrid, 'linear', 'extrap'); y = y(:);
end
