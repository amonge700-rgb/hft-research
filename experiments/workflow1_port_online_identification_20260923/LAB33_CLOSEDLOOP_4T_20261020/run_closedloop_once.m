% Isolated retry of the existing LAB31 distributed-network DAB model.
root = fileparts(mfilename('fullpath'));
cd(root);
addpath(root, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
mdl = 'DualActiveBridgePlant_CurrentCnt';
load_system(mdl);
assert(strcmp(which('DAB_PowerCircuit.slx'), fullfile(root, 'DAB_PowerCircuit.slx')));
assert(strcmp(which([mdl '.slx']), fullfile(root, [mdl '.slx'])));
L = readmatrix(fullfile(root, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(root, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(root, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
assert(min(eig((L+L.')/2))>0 && min(eig((R+R.')/2))>0);
L_wf1 = (L+L.')/2;
R_wf1 = (R+R.')/2;
epsF = 1e-14;
Cnode_wf1 = (C+C.')/2 + epsF*eye(58);
Fsw = 100000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);
if ~exist('wf1_stop_s','var')
    wf1_stop_s = 2e-5;
end
assert(isnumeric(wf1_stop_s) && isscalar(wf1_stop_s) && wf1_stop_s>=0);
if exist('wf1_local_dt','var')
    solver_block = [mdl sprintf('/Solver\nConfiguration')];
    set_param(solver_block,'UseLocalSolver','on', ...
        'LocalSolverChoice','NE_BACKWARD_EULER_ADVANCER', ...
        'LocalSolverSampleTime',num2str(wf1_local_dt,17));
end
assert(abs(Tsw-10e-6)<1e-15);
sensor = 'DAB_PowerCircuit/WF1_Is_port';
ports = get_param(sensor, 'PortHandles');
assert(numel(ports.Outport)==1 && get_param(ports.Outport(1),'Line')==-1);
add_block('simulink/Sinks/Terminator', 'DAB_PowerCircuit/WF1_Is_terminator', 'Position', [1390 315 1410 335]);
term = get_param('DAB_PowerCircuit/WF1_Is_terminator','PortHandles');
add_line('DAB_PowerCircuit',ports.Outport(1),term.Inport(1),'autorouting','on');
set_param(mdl,'Solver','ode15s','MinStep','auto','MaxStep','1e-8', ...
    'RelTol','1e-3','SimscapeLogType','all','SimscapeLogToSDI','off');
if exist('wf1_local_dt','var')
    fprintf('WF1_LOCAL_SOLVER backward_euler dt=%.12g\n',wf1_local_dt);
end
fprintf('WF1_CLOSEDLOOP_START Fsw=%g stop=%.12g maxstep=1e-8 epsF=%g\n',Fsw,wf1_stop_s,epsF);
try
    out = sim(mdl,'StopTime',num2str(wf1_stop_s,17));
    assert(~isempty(out.tout) && out.tout(end)>=wf1_stop_s-1e-12);
    fprintf('WF1_SOLVER_RETURNED n=%d end=%.12g\n',numel(out.tout),out.tout(end));
    if wf1_stop_s==0
        return;
    end
    s = out.simlog.DAB_PowerCircuit;
    p = s.Vpinv.Voltage_Sensor.V.series;
    q = s.Vsinv.Voltage_Sensor.V.series;
    a = s.CurrentSensor1.Current_Sensor.I.series;
    b = s.WF1_Is_port.Current_Sensor.I.series;
    tp = p.time; vp = p.values('V');
    ts = q.time; vs = q.values('V');
    ti = a.time; ip = a.values('A');
    tj = b.time; is = b.values('A');
    assert(all(isfinite([vp(:);vs(:);ip(:);is(:)])));
    if exist('wf1_export_nodes','var') && wf1_export_nodes
        node_series = s.WF1_IW58_C.v.series;
        tnode = node_series.time;
        raw_nodes = node_series.values('V');
        if size(raw_nodes,1)==numel(tnode)
            vterm = raw_nodes(:,[1,29,30,58]);
        elseif size(raw_nodes,2)==numel(tnode)
            vterm = raw_nodes([1,29,30,58],:).';
        else
            error('Unexpected node-voltage log shape');
        end
        assert(size(vterm,2)==4 && all(isfinite(vterm(:))));
        fprintf('WF1_NODE_EXPORT n=%d shape=%dx%d\n',numel(tnode),size(raw_nodes,1),size(raw_nodes,2));
    end
    if exist('wf1_local_dt','var')
        output_name = sprintf('closedloop_%dus_%gns_ports.mat',round(wf1_stop_s*1e6),wf1_local_dt*1e9);
    else
        output_name = sprintf('closedloop_%dus_ports.mat',round(wf1_stop_s*1e6));
    end
    if exist('wf1_export_nodes','var') && wf1_export_nodes
        output_name = strrep(output_name,'.mat','_nodes.mat');
        save(fullfile(root,output_name), ...
            'tp','vp','ts','vs','ti','ip','tj','is','tnode','vterm','epsF','-v7.3');
    else
        save(fullfile(root,output_name), ...
            'tp','vp','ts','vs','ti','ip','tj','is','epsF','-v7.3');
    end
    fprintf('WF1_CLOSEDLOOP_OK n=%d end=%.12g vp=[%.6g %.6g] vs=[%.6g %.6g] ip=[%.6g %.6g] is=[%.6g %.6g]\n', ...
      numel(out.tout),out.tout(end),min(vp),max(vp),min(vs),max(vs),min(ip),max(ip),min(is),max(is));
catch ex
    fprintf(2,'WF1_CLOSEDLOOP_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end
