% Exploratory single TPS point: 0.1*Tsw extra delay of the second leg on each bridge.
% The closed-loop outer phase command, 56-turn plant, and four-terminal sensors are unchanged.
root = fileparts(mfilename('fullpath'));
assert(isfile(fullfile(root, 'DAB_DesignSheet.mlx')));
assert(isfolder(fullfile(root, '+wf1iw')));
cd(root); addpath(root, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
pg = 'PulseGenerator';
top = 'DualActiveBridgePlant_CurrentCnt';
load_system(pg); load_system(top);
assert(strcmp(which('PulseGenerator.slx'), fullfile(root, 'PulseGenerator.slx')));
assert(strcmp(which('DAB_PowerCircuit.slx'), fullfile(root, 'DAB_PowerCircuit.slx')));

L = readmatrix(fullfile(root, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(root, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(root, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
L_wf1 = (L+L.')/2; R_wf1 = (R+R.')/2;
epsF = 1e-14; Cnode_wf1 = (C+C.')/2 + epsF*eye(58);
Fsw = 100000; Tsw = 1/Fsw; Tlpf = 1/(2*pi*Fsw/10);

% Preserve the SPS source model; change only this directory's PulseGenerator copy.
assert(getSimulinkBlockHandle([pg '/PrimaryLeg2Delay']) == -1, ...
    'TPS generator already modified: do not silently rerun.');
delay = find_system(pg, 'SearchDepth', 1, 'BlockType', 'VariableTransportDelay');
assert(numel(delay) == 2);
add_block(delay{1}, [pg '/PrimaryLeg2Delay'], 'Position', [705 600 770 660]);
add_block(delay{1}, [pg '/SecondaryLeg2Delay'], 'Position', [705 690 770 750]);
add_block('simulink/Sources/Constant', [pg '/PrimaryLeg2DelayTime'], ...
    'Value', 'Tsw/4 + 0.1*Tsw', 'Position', [545 615 610 640]);
add_block('simulink/Sources/Constant', [pg '/SecondaryLeg2Offset'], ...
    'Value', '0.1*Tsw', 'Position', [445 780 510 805]);
add_block('simulink/Math Operations/Sum', [pg '/SecondaryLeg2DelayTime'], ...
    'Inputs', '++', 'Position', [610 770 640 820]);
add_block([pg '/Comparator1'], [pg '/P2High'], 'Position', [815 575 865 605]);
add_block([pg '/Comparator'], [pg '/P2Low'], 'Position', [815 625 865 655]);
add_block([pg '/Comparator3'], [pg '/S2High'], 'Position', [815 685 865 715]);
add_block([pg '/Comparator2'], [pg '/S2Low'], 'Position', [815 735 865 765]);

add_line(pg, 'Carrier/1', 'PrimaryLeg2Delay/1', 'autorouting', 'on');
add_line(pg, 'Carrier/1', 'SecondaryLeg2Delay/1', 'autorouting', 'on');
add_line(pg, 'PrimaryLeg2DelayTime/1', 'PrimaryLeg2Delay/2', 'autorouting', 'on');
add_line(pg, 'Degrre to DelayTime/1', 'SecondaryLeg2DelayTime/1', 'autorouting', 'on');
add_line(pg, 'SecondaryLeg2Offset/1', 'SecondaryLeg2DelayTime/2', 'autorouting', 'on');
add_line(pg, 'SecondaryLeg2DelayTime/1', 'SecondaryLeg2Delay/2', 'autorouting', 'on');
add_line(pg, 'PrimaryLeg2Delay/1', 'P2High/1', 'autorouting', 'on');
add_line(pg, 'Constant/1', 'P2High/2', 'autorouting', 'on');
add_line(pg, 'Constant/1', 'P2Low/1', 'autorouting', 'on');
add_line(pg, 'PrimaryLeg2Delay/1', 'P2Low/2', 'autorouting', 'on');
add_line(pg, 'SecondaryLeg2Delay/1', 'S2High/1', 'autorouting', 'on');
add_line(pg, 'Constant/1', 'S2High/2', 'autorouting', 'on');
add_line(pg, 'Constant/1', 'S2Low/1', 'autorouting', 'on');
add_line(pg, 'SecondaryLeg2Delay/1', 'S2Low/2', 'autorouting', 'on');
delete_line(pg, 'Comparator1/1', 'Mux/3');
delete_line(pg, 'Comparator/1', 'Mux/4');
delete_line(pg, 'Comparator3/1', 'Mux1/3');
delete_line(pg, 'Comparator2/1', 'Mux1/4');
add_line(pg, 'P2High/1', 'Mux/3', 'autorouting', 'on');
add_line(pg, 'P2Low/1', 'Mux/4', 'autorouting', 'on');
add_line(pg, 'S2High/1', 'Mux1/3', 'autorouting', 'on');
add_line(pg, 'S2Low/1', 'Mux1/4', 'autorouting', 'on');
save_system(pg);

ref = [top '/Sine Wave'];
assert(str2double(get_param(ref, 'Amplitude')) == 8);
assert(str2double(get_param(ref, 'Phase')) == 0);
set_param(ref, 'Amplitude', '2', 'Phase', 'pi/2');
solver = [top sprintf('/Solver\nConfiguration')];
set_param(solver, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', '5e-9');
set_param(top, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', '1e-8', ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');

% Log the actual four commands per bridge after the original gate drivers.
add_block('simulink/Sinks/To Workspace', [top '/WF1_TPS_GatesP'], ...
    'VariableName', 'wf1_tps_gates_p', 'SaveFormat', 'Structure With Time', ...
    'Position', [195 600 305 630]);
add_block('simulink/Sinks/To Workspace', [top '/WF1_TPS_GatesS'], ...
    'VariableName', 'wf1_tps_gates_s', 'SaveFormat', 'Structure With Time', ...
    'Position', [195 650 305 680]);
add_line(top, 'PulseGeneratorUnit/1', 'WF1_TPS_GatesP/1', 'autorouting', 'on');
add_line(top, 'PulseGeneratorUnit/2', 'WF1_TPS_GatesS/1', 'autorouting', 'on');
save_system(top);

fprintf('WF1_LAB47_START stop=8e-5 Fsw=%g inner_leg_delay=%g s\n', Fsw, 0.1*Tsw);
try
    out = sim(top, 'StopTime', '8e-5');
    assert(~isempty(out.tout) && out.tout(end) >= 8e-5-1e-12);
    s = out.simlog.DAB_PowerCircuit;
    v = s.WF1_IW58_C.v.series;
    t = time(v); raw = values(v, 'V');
    if size(raw,1) == numel(t), vterm = raw(:, [1 29 30 58]);
    else, assert(size(raw,2) == numel(t)); vterm = raw([1 29 30 58], :).'; end
    traces = {s.CurrentSensor1.Current_Sensor.I.series, ...
        s.WF1_Ip_return.Current_Sensor.I.series, ...
        s.WF1_Is_port.Current_Sensor.I.series, ...
        s.WF1_Is_return.Current_Sensor.I.series};
    iterm = zeros(numel(t), 4);
    for k = 1:4
        tk = time(traces{k});
        assert(numel(tk) == numel(t));
        assert(max(abs(tk(:)-t(:))) < 1e-12);
        iterm(:,k) = values(traces{k}, 'A');
    end
    gates_p = out.get('wf1_tps_gates_p'); gates_s = out.get('wf1_tps_gates_s');
    assert(all(isfinite([vterm(:);iterm(:)])));
    save(fullfile(root, 'tps_probe_80us.mat'), 't', 'vterm', 'iterm', ...
        'gates_p', 'gates_s', 'epsF', '-v7.3');
    writematrix([t(:) vterm iterm], fullfile(root, 'tps_probe_80us.csv'));
    fprintf('WF1_LAB47_OK n=%d end=%.12g rms_i=[%.6g %.6g %.6g %.6g]\n', ...
        numel(t), t(end), sqrt(mean(iterm.^2)));
catch ex
    fprintf(2, 'WF1_LAB47_FAIL %s\n', getReport(ex, 'extended', 'hyperlinks', 'off'));
    rethrow(ex);
end
