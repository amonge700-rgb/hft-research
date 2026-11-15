% LAB40: one normal operating-condition change at a time, not PWM wiring.
if ~exist('condition_mode', 'var')
    condition_mode = 'amp12';
end
assert(any(strcmp(condition_mode, {'amp12', 'bus90'})));
root = fileparts(mfilename('fullpath'));
source = fullfile(fileparts(root), 'LAB38_FOUR_CURRENT_DAB_20261026');
cd(source);
addpath(source, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
top = 'DualActiveBridgePlant_CurrentCnt';
load_system(top);
assert(strcmp(which('DAB_PowerCircuit.slx'), fullfile(source, 'DAB_PowerCircuit.slx')));

L = readmatrix(fullfile(source, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(source, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(source, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
L_wf1 = (L + L.')/2;
R_wf1 = (R + R.')/2;
epsF = 1e-14;
Cnode_wf1 = (C + C.')/2 + epsF*eye(58);
Fsw = 100000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);

reference_block = [top '/Sine Wave'];
original_amplitude = str2double(get_param(reference_block, 'Amplitude'));
assert(original_amplitude == 8);
if strcmp(condition_mode, 'amp12')
    set_param(reference_block, 'Amplitude', '12'); % Normal load-command change, in memory only.
    assert(str2double(get_param(reference_block, 'Amplitude')) == 12);
else
    bus_block = 'DAB_PowerCircuit/DC Voltage Source1';
    assert(strcmp(get_param(bus_block, 'v0'), 'Vout'));
    set_param(bus_block, 'v0', '0.9*Vout'); % Normal 10% DC-bus variation, in memory only.
    assert(str2double(get_param(reference_block, 'Amplitude')) == 8);
end
solver_block = [top sprintf('/Solver\nConfiguration')];
set_param(solver_block, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', '5e-9');
set_param(top, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', '1e-8', ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');
fprintf('WF1_LAB40_START mode=%s Ipref_amp_original=%g Fsw=%g stop=8e-5\n', ...
    condition_mode, original_amplitude, Fsw);
try
    out = sim(top, 'StopTime', '8e-5');
    assert(~isempty(out.tout) && out.tout(end) >= 8e-5-1e-12);
    s = out.simlog.DAB_PowerCircuit;
    v = s.WF1_IW58_C.v.series;
    t = v.time;
    raw = v.values('V');
    if size(raw, 1) == numel(t)
        vterm = raw(:, [1 29 30 58]);
    else
        assert(size(raw, 2) == numel(t));
        vterm = raw([1 29 30 58], :).';
    end
    traces = {s.CurrentSensor1.Current_Sensor.I.series, ...
        s.WF1_Ip_return.Current_Sensor.I.series, ...
        s.WF1_Is_port.Current_Sensor.I.series, ...
        s.WF1_Is_return.Current_Sensor.I.series};
    iterm = zeros(numel(t), 4);
    for k = 1:4
        tk = traces{k}.time;
        assert(numel(tk) == numel(t));
        assert(max(abs(tk(:)-t(:))) < 1e-12);
        iterm(:, k) = traces{k}.values('A');
    end
    assert(all(isfinite([vterm(:); iterm(:)])));
    save(fullfile(root, ['closedloop_80us_5ns_four_current_' condition_mode '.mat']), ...
        't', 'vterm', 'iterm', 'original_amplitude', 'condition_mode', 'epsF', '-v7.3');
    writematrix([t(:) vterm iterm], ...
        fullfile(root, ['closedloop_80us_5ns_four_current_' condition_mode '.csv']));
    fprintf('WF1_LAB40_OK mode=%s n=%d end=%.12g rms_i=[%.6g %.6g %.6g %.6g]\n', ...
        condition_mode, numel(t), t(end), sqrt(mean(iterm.^2)));
catch ex
    fprintf(2, 'WF1_LAB40_FAIL %s\n', getReport(ex, 'extended', 'hyperlinks', 'off'));
    rethrow(ex);
end
