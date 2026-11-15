% Run the independent, physically closed-loop R21a three-capacitor copy.
root = fileparts(mfilename('fullpath'));
cd(root);
addpath(root, '-begin');
load_system('FullBridge');
load_system('GateDriver');
load_system('PulseGenerator');
load_system('DAB_PowerCircuit');
mdl = 'DualActiveBridgePlant_CurrentCnt';
load_system(mdl);
assert(strcmp(which('DAB_PowerCircuit.slx'), fullfile(root, 'DAB_PowerCircuit.slx')));
assert(strcmp(which([mdl '.slx']), fullfile(root, [mdl '.slx'])));
for name = {'WF1_Cp','WF1_Cs','WF1_Cps','WF1_Is_port','WF1_Vps'}
    assert(getSimulinkBlockHandle(['DAB_PowerCircuit/' name{1}]) > 0);
end
if ~exist('wf1_variant','var')
    wf1_variant = 'three_c';
end
assert(ismember(wf1_variant, {'three_c','no_cap','fixture','bias2'}));
if strcmp(wf1_variant,'no_cap')
    for name = {'WF1_Cp','WF1_Cs','WF1_Cps'}
        delete_block(['DAB_PowerCircuit/' name{1}]);
    end
elseif strcmp(wf1_variant,'fixture')
    tr = get_param('DAB_PowerCircuit/Ideal Transformer','PortHandles');
    leak = get_param('DAB_PowerCircuit/Ll1','PortHandles');
    caplib = 'fl_lib/Electrical/Electrical Elements/Capacitor';
    extras = {'WF1_Cgp','8e-12',[leak.LConn(1),tr.LConn(2)]; ...
              'WF1_Cgs','12e-12',[tr.RConn(1),tr.RConn(2)]};
    for k = 1:2
        block = ['DAB_PowerCircuit/' extras{k,1}];
        add_block(caplib,block,'Position',[940 390+55*k 980 425+55*k]);
        set_param(block,'c',extras{k,2},'r','1e-6','g','0');
        h = get_param(block,'PortHandles');
        nodes = extras{k,3};
        add_line('DAB_PowerCircuit',h.LConn(1),nodes(1),'autorouting','on');
        add_line('DAB_PowerCircuit',h.RConn(1),nodes(2),'autorouting','on');
    end
elseif strcmp(wf1_variant,'bias2')
    set_param([mdl '/Sine Wave'],'Bias','2');
end

if ~exist('wf1_local_dt','var')
    wf1_local_dt = 5e-9;
end
assert(ismember(wf1_local_dt, [5e-9,2e-9]));
Fsw = 100000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);
stop_s = 80e-6;
assert(exist('N','var')==1 && isscalar(N) && isfinite(N));
assert(exist('LTyp','var')==1 && isscalar(LTyp) && isfinite(LTyp));
solver_block = [mdl sprintf('/Solver\nConfiguration')];
set_param(solver_block,'UseLocalSolver','on', ...
    'LocalSolverChoice','NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime',num2str(wf1_local_dt,17));
set_param(mdl,'Solver','ode15s','MinStep','auto', ...
    'MaxStep',num2str(wf1_local_dt,17), 'RelTol','1e-3', ...
    'SimscapeLogType','all','SimscapeLogToSDI','off');
fprintf('WF1_3C_SIM_START variant=%s dt=%.12g stop=%.12g Fsw=%.12g N=%.12g L=%.12g\n', ...
    wf1_variant,wf1_local_dt,stop_s,Fsw,N,LTyp);

try
    out = sim(mdl,'StopTime',num2str(stop_s,17));
    assert(~isempty(out.tout) && out.tout(end)>=stop_s-1e-12);
    s = out.simlog.DAB_PowerCircuit;
    p = s.Vpinv.Voltage_Sensor.V.series;
    q = s.Vsinv.Voltage_Sensor.V.series;
    x = s.WF1_Vps.Voltage_Sensor.V.series;
    a = s.CurrentSensor1.Current_Sensor.I.series;
    b = s.WF1_Is_port.Current_Sensor.I.series;
    tp = p.time; vp_raw = p.values('V');
    ts = q.time; vs_raw = q.values('V');
    tx = x.time; vps_raw = x.values('V');
    ti = a.time; ip_raw = a.values('A');
    tj = b.time; is_raw = b.values('A');
    t = (0:round(stop_s/wf1_local_dt)).' * wf1_local_dt;
    vp = interp_unique(tp,vp_raw,t);
    vs = interp_unique(ts,vs_raw,t);
    vps = interp_unique(tx,vps_raw,t);
    ip = interp_unique(ti,ip_raw,t);
    is = interp_unique(tj,is_raw,t);
    assert(all(isfinite([vp;vs;vps;ip;is])));
    tag = sprintf('%gns',wf1_local_dt*1e9);
    if ~strcmp(wf1_variant,'three_c')
        tag = [wf1_variant '_' tag];
    end
    mat_path = fullfile(fileparts(root),['raw_' tag '.mat']);
    csv_path = fullfile(fileparts(root),['ports_' tag '.csv']);
    json_path = fullfile(fileparts(root),['background_' tag '.json']);
    save(mat_path,'tp','vp_raw','ts','vs_raw','tx','vps_raw', ...
        'ti','ip_raw','tj','is_raw','t','vp','vs','vps','ip','is', ...
        'Fsw','N','LTyp','wf1_local_dt','-v7.3');
    writematrix([t,vp,vs,vps,ip,is],csv_path);
    bg = struct('Fsw_Hz',Fsw,'turn_ratio_primary_over_secondary',N, ...
        'leakage_L_H',LTyp,'leakage_R_Ohm',0.02, ...
        'leakage_parallel_G_S',1e-9,'sample_dt_s',wf1_local_dt, ...
        'columns',{{'t_s','vp_V','vs_V','vps_V','ip_A','is_A'}});
    f = fopen(json_path,'w');
    assert(f>0);
    fprintf(f,'%s\n',jsonencode(bg));
    fclose(f);
    fprintf('WF1_3C_SIM_OK n_solver=%d n_uniform=%d end=%.12g\n', ...
        numel(out.tout),numel(t),out.tout(end));
    fprintf('WF1_3C_PORT_RANGE vp=[%.6g,%.6g] vs=[%.6g,%.6g] vps=[%.6g,%.6g] ip=[%.6g,%.6g] is=[%.6g,%.6g]\n', ...
        min(vp),max(vp),min(vs),max(vs),min(vps),max(vps), ...
        min(ip),max(ip),min(is),max(is));
catch ex
    fprintf(2,'WF1_3C_SIM_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end

function y = interp_unique(t,x,tgrid)
    [tu,idx] = unique(t(:),'last');
    xu = x(idx);
    assert(numel(tu)>2 && all(diff(tu)>0));
    assert(tgrid(1)>=tu(1)-1e-12 && tgrid(end)<=tu(end)+1e-12);
    y = interp1(tu,xu,tgrid,'linear','extrap');
    y = y(:);
end
