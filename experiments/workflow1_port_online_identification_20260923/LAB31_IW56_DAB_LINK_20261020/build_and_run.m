function build_and_run()
root = fileparts(mfilename('fullpath'));
parent = fileparts(root);
cd(root);
addpath(root, '-begin');
mdl = 'DAB_PowerCircuit';
top = 'DualActiveBridgePlant_CurrentCnt';
load_system('wf1iw_lib');
load_system(mdl);
load_system(top);
assert(strcmp(which([mdl '.slx']), fullfile(root, [mdl '.slx'])));
L = readmatrix(fullfile(parent, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(parent, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(parent, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]));
assert(isequal(size(C), [58 58]));
assert(min(eig((L+L.')/2)) > 0 && min(eig((R+R.')/2)) > 0);
epsF = 1e-14; % Numeric regularization of Cnode's two exact mapping null modes.
assignin('base', 'L_wf1', (L+L.')/2);
assignin('base', 'R_wf1', (R+R.')/2);
assignin('base', 'Cnode_wf1', (C+C.')/2 + epsF*eye(58));
fprintf('WF1_LAB31_CAP_REG relative_trace=%.9g\n', 58*epsF/trace(C));
fprintf('WF1_LAB31_R_OFFDIAG_REL=%.9g\n', norm(R-diag(diag(R)), 'fro')/norm(R, 'fro'));
lib = find_system('wf1iw_lib', 'SearchDepth', 2, 'Type', 'Block');
li = find(contains(lib, 'coupled_inductor_fullL_56'), 1);
ci = find(contains(lib, 'matrix_capacitance_58'), 1);
assert(~isempty(li) && ~isempty(ci), 'Compiled component blocks missing');

delete_block([mdl '/Ideal Transformer']);
ind = [mdl '/WF1_IW56_L'];
cap = [mdl '/WF1_IW58_C'];
add_block(lib{li}, ind, 'Position', [670 360 960 900]);
add_block(lib{ci}, cap, 'Position', [1040 360 1260 900]);
set_param(ind, 'R', 'R_wf1', 'L', 'L_wf1');
set_param(cap, 'C', 'Cnode_wf1');
lh = get_param(ind, 'PortHandles');
ch = get_param(cap, 'PortHandles');
assert(numel(lh.LConn)==112 && numel(ch.LConn)==59, 'Unexpected port count');
w = lh.LConn;
for k = [1:27, 29:55]
    add_line(mdl, w(2*k), w(2*k+1), 'autorouting', 'on');
end
nodes = [w(1), w(2:2:56), w(57), w(58:2:112)];
assert(numel(nodes)==58);
for k=1:58
    add_line(mdl, ch.LConn(k), nodes(k), 'autorouting', 'on');
end
ll = get_param([mdl '/Ll1'], 'PortHandles');
vp = get_param([mdl '/Vpinv'], 'PortHandles');
vs = get_param([mdl '/Vsinv'], 'PortHandles');
bs = get_param([mdl '/2ndFullBridge'], 'PortHandles');
add_line(mdl, ll.RConn(1), nodes(1), 'autorouting', 'on');
add_line(mdl, vp.RConn(1), nodes(29), 'autorouting', 'on');
add_line(mdl, vs.RConn(1), nodes(58), 'autorouting', 'on');

is = [mdl '/WF1_Is_port'];
add_block([mdl '/CurrentSensor1'], is, 'Position', [1280 320 1340 370]);
sh = get_param(is, 'PortHandles');
assert(get_param(bs.RConn(1), 'Line')~=-1, 'Secondary bridge port disconnected');
delete_line(get_param(bs.RConn(1), 'Line'));
add_line(mdl, bs.RConn(1), sh.LConn(1), 'autorouting', 'on');
add_line(mdl, sh.RConn(1), vs.LConn(1), 'autorouting', 'on');
add_line(mdl, sh.RConn(1), nodes(30), 'autorouting', 'on');
refs = find_system(mdl, 'SearchDepth', 1, 'Name', 'Electrical Reference1');
assert(numel(refs)==1, 'Chassis reference not found');
rh = get_param(refs{1}, 'PortHandles');
rp = [rh.LConn(:);rh.RConn(:)];
add_line(mdl, ch.LConn(59), rp(1), 'autorouting', 'on');
for k=1:59
    assert(get_param(ch.LConn(k), 'Line')~=-1, 'C terminal not wired');
end
save_system(mdl);
fprintf('WF1_LAB31_MODEL_SAVED %s\n', which([mdl '.slx']));
set_param(top, 'Solver', 'ode15s', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off', 'MaxStep', '5e-9', 'MinStep', '1e-15');
fprintf('WF1_LAB31_SIM_START stop=1.6e-5 maxstep=5e-9\n');
try
    out = sim(top, 'StopTime', '1.6e-5');
    assert(~isempty(out.tout) && out.tout(end)>=1.6e-5-1e-12);
    s = out.simlog.DAB_PowerCircuit;
    tp = s.Vpinv.Voltage_Sensor.V.series.time;
    vp = s.Vpinv.Voltage_Sensor.V.series.values('V');
    vs = s.Vsinv.Voltage_Sensor.V.series.values('V');
    ip = s.CurrentSensor1.Current_Sensor.I.series.values('A');
    is = s.WF1_Is_port.Current_Sensor.I.series.values('A');
    assert(numel(tp)==numel(vp) && numel(tp)==numel(vs));
    assert(numel(tp)==numel(ip) && numel(tp)==numel(is));
    assert(all(isfinite([vp(:);vs(:);ip(:);is(:)])));
    save(fullfile(root, 'closedloop_16us_ports.mat'), 'tp', 'vp', 'vs', 'ip', 'is', 'epsF', '-v7.3');
    fprintf('WF1_LAB31_SIM_OK points=%d end=%.12g\n', numel(out.tout), out.tout(end));
    fprintf('WF1_LAB31_PORTS_SAVED n=%d vp=[%.8g,%.8g] vs=[%.8g,%.8g] ip=[%.8g,%.8g] is=[%.8g,%.8g]\n', ...
        numel(tp), min(vp), max(vp), min(vs), max(vs), min(ip), max(ip), min(is), max(is));
catch ex
    fprintf(2, 'WF1_LAB31_SIM_FAIL %s\n', getReport(ex, 'extended', 'hyperlinks', 'off'));
    rethrow(ex);
end
end
