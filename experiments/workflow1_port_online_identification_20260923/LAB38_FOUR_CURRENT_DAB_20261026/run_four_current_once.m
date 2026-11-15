% Four-terminal current logging on an isolated copy of the LAB33 DAB model.
root = fileparts(mfilename('fullpath'));
cd(root);
addpath(root, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
top = 'DualActiveBridgePlant_CurrentCnt';
load_system(top);
assert(strcmp(which('DAB_PowerCircuit.slx'), fullfile(root, 'DAB_PowerCircuit.slx')));

L = readmatrix(fullfile(root, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(root, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(root, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
L_wf1 = (L + L.')/2;
R_wf1 = (R + R.')/2;
epsF = 1e-14;
Cnode_wf1 = (C + C.')/2 + epsF*eye(58);
Fsw = 100000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);

mdl = 'DAB_PowerCircuit';
lp = get_param([mdl '/WF1_IW56_L'], 'PortHandles');
bridges = {'1stFullBridge', '2ndFullBridge'};
voltages = {'Vpinv', 'Vsinv'};
names = {'WF1_Ip_return', 'WF1_Is_return'};
terminals = [56, 112];
cap_nodes = [29, 58];
positions = {[460 800 520 850], [1370 800 1430 850]};
for k = 1:2
    path = [mdl '/' names{k}];
    if getSimulinkBlockHandle(path) == -1
        bh = get_param([mdl '/' bridges{k}], 'PortHandles');
        assert(get_param(bh.RConn(2), 'Line') ~= -1, 'Bridge return is already disconnected');
        add_block([mdl '/CurrentSensor1'], path, 'Position', positions{k});
        sh = get_param(path, 'PortHandles');
        delete_line(get_param(bh.RConn(2), 'Line'));
        add_line(mdl, bh.RConn(2), sh.LConn(1), 'autorouting', 'on');
        add_line(mdl, sh.RConn(1), lp.LConn(terminals(k)), 'autorouting', 'on');
        % The L, C, and voltage-sensor ports already share one winding-side node.
        sink = [path '_terminator'];
        add_block('simulink/Sinks/Terminator', sink, ...
            'Position', [positions{k}(3)+35 positions{k}(2)+10 positions{k}(3)+55 positions{k}(2)+30]);
        th = get_param(sink, 'PortHandles');
        add_line(mdl, sh.Outport(1), th.Inport(1), 'autorouting', 'on');
    end
    pc = get_param(path, 'PortConnectivity');
    destinations = pc(end).DstBlock;
    assert(any(destinations == getSimulinkBlockHandle([mdl '/WF1_IW56_L'])));
    assert(any(destinations == getSimulinkBlockHandle([mdl '/WF1_IW58_C'])));
    assert(any(destinations == getSimulinkBlockHandle([mdl '/' voltages{k}])));
    fprintf('WF1_FOUR_CURRENT_SENSOR %s bridge=%s terminal=%d\n', names{k}, bridges{k}, cap_nodes(k));
end

old_secondary = get_param([mdl '/WF1_Is_port'], 'PortHandles');
if get_param(old_secondary.Outport(1), 'Line') == -1
    sink = [mdl '/WF1_Is_terminator'];
    add_block('simulink/Sinks/Terminator', sink, 'Position', [1450 315 1470 335]);
    th = get_param(sink, 'PortHandles');
    add_line(mdl, old_secondary.Outport(1), th.Inport(1), 'autorouting', 'on');
end
save_system(mdl);

solver_block = [top sprintf('/Solver\nConfiguration')];
set_param(solver_block, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', '5e-9');
set_param(top, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', '1e-8', ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');
fprintf('WF1_FOUR_CURRENT_START stop=8e-5 Fsw=%g local_dt=5e-9\n', Fsw);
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
    save(fullfile(root, 'closedloop_80us_5ns_four_current.mat'), ...
        't', 'vterm', 'iterm', 'epsF', '-v7.3');
    writematrix([t(:) vterm iterm], ...
        fullfile(root, 'closedloop_80us_5ns_four_current.csv'));
    fprintf('WF1_FOUR_CURRENT_OK n=%d end=%.12g rms_i=[%.6g %.6g %.6g %.6g]\n', ...
        numel(t), t(end), sqrt(mean(iterm.^2)));
catch ex
    fprintf(2, 'WF1_FOUR_CURRENT_FAIL %s\n', getReport(ex, 'extended', 'hyperlinks', 'off'));
    rethrow(ex);
end
