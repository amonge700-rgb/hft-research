% LAB48: identical 100 ns commanded dead time for SPS/TPS, fixed TPS inner shift.
% The 1 us TPS point was fixed in LAB47 and is NOT an RMS/ZVS optimum.
root = fileparts(mfilename('fullpath'));
cd(root); addpath(root, '-begin');
assert(isfile(fullfile(root,'DAB_DesignSheet.mlx')) && isfolder(fullfile(root,'+wf1iw')));
load_system('wf1iw_lib'); load_system('DAB_PowerCircuit');
pg = 'PulseGenerator'; top = 'DualActiveBridgePlant_CurrentCnt';
load_system(pg); load_system(top);
assert(strcmp(which('PulseGenerator.slx'), fullfile(root,'PulseGenerator.slx')));
assert(getSimulinkBlockHandle([pg '/PrimaryLeg2Delay']) ~= -1);
already_built = getSimulinkBlockHandle([pg '/WF1_DeadTime_P']) ~= -1;

L = readmatrix(fullfile(root,'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(root,'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(root,'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L),[56 56]) && isequal(size(R),[56 56]) && isequal(size(C),[58 58]));
L_wf1 = (L+L.')/2; R_wf1 = (R+R.')/2;
epsF = 1e-14; Cnode_wf1 = (C+C.')/2 + epsF*eye(58);
Fsw = 100000; Tsw = 1/Fsw; Tlpf = 1/(2*pi*Fsw/10);
deadtime_s = 100e-9;
set_param([pg '/PrimaryLeg2DelayTime'],'Value','Tsw/4 + inner_shift_s');
set_param([pg '/SecondaryLeg2Offset'],'Value','inner_shift_s');

% Delay each command's rising transition; a falling transition is immediate.
% Since complementary commands never overlap at the input, this creates
% a 100 ns both-off interval on each leg without changing carrier timing.
if ~already_built
for bridge = 1:2
    if bridge == 1, mux = 'Mux'; tag = 'P'; else, mux = 'Mux1'; tag = 'S'; end
    dname = ['WF1_DeadTime_' tag]; aname = ['WF1_DeadAnd_' tag];
    add_block('simulink/Continuous/Transport Delay',[pg '/' dname], ...
        'DelayTime','deadtime_s','InitialOutput','[0 0 0 0]', ...
        'Position',[1100 310+bridge*130 1160 350+bridge*130]);
    add_block('simulink/Logic and Bit Operations/Logical Operator',[pg '/' aname], ...
        'Operator','AND','Inputs','2', ...
        'Position',[1210 310+bridge*130 1260 350+bridge*130]);
    src = get_param([pg '/' mux],'PortHandles');
    dstline = get_param(src.Outport(1),'Line');
    assert(dstline ~= -1);
    dst = get_param(dstline,'DstPortHandle');
    assert(numel(dst) == 1, 'Unexpected gate-vector fanout');
    dh = get_param([pg '/' dname],'PortHandles');
    ah = get_param([pg '/' aname],'PortHandles');
    delete_line(dstline);
    add_line(pg,src.Outport(1),dh.Inport(1));
    add_line(pg,src.Outport(1),ah.Inport(1));
    add_line(pg,dh.Outport(1),ah.Inport(2));
    add_line(pg,ah.Outport(1),dst(1));
end
save_system(pg);
else
    assert(getSimulinkBlockHandle([pg '/WF1_DeadTime_S']) ~= -1);
end
% R2021b Transport Delay requires double, while the comparator Mux is boolean.
for bridge = 1:2
    if bridge == 1, mux = 'Mux'; tag = 'P'; else, mux = 'Mux1'; tag = 'S'; end
    cname = ['WF1_GateDouble_' tag]; dname = ['WF1_DeadTime_' tag];
    if getSimulinkBlockHandle([pg '/' cname]) == -1
        add_block('simulink/Signal Attributes/Data Type Conversion',[pg '/' cname], ...
            'OutDataTypeStr','double','Position',[1030 310+bridge*130 1080 350+bridge*130]);
        delete_line(pg,[mux '/1'],[dname '/1']);
        add_line(pg,[mux '/1'],[cname '/1']);
        add_line(pg,[cname '/1'],[dname '/1']);
    end
end
save_system(pg);

ref = [top '/Sine Wave'];
assert(str2double(get_param(ref,'Amplitude')) == 2);
set_param(ref,'Phase','pi/2');
solver = [top sprintf('/Solver\nConfiguration')];
set_param(solver,'UseLocalSolver','on','LocalSolverChoice', ...
    'NE_BACKWARD_EULER_ADVANCER','LocalSolverSampleTime','5e-9');
set_param(top,'Solver','ode15s','MinStep','auto','MaxStep','1e-8', ...
    'RelTol','1e-3','SimscapeLogType','all','SimscapeLogToSDI','off');

names = {'sps','tps'};
shifts = [0,1e-6];
refs = [2,2.5]; % TPS approximate power-match attempt; no Fisher-based tuning.
for q = 1:2
    mode = names{q}; inner_shift_s = shifts(q);
    set_param(ref,'Amplitude',num2str(refs(q),'%.12g'));
    fprintf('WF1_LAB48_START mode=%s shift=%.12g ref=%.12g deadtime=%.12g\n', ...
        mode,inner_shift_s,refs(q),deadtime_s);
    try
        out = sim(top,'StopTime','8e-5');
        s = out.simlog.DAB_PowerCircuit;
        vs = s.WF1_IW58_C.v.series;
        t = time(vs); raw = values(vs,'V');
        if size(raw,1) == numel(t), vterm = raw(:,[1 29 30 58]);
        else, assert(size(raw,2) == numel(t)); vterm = raw([1 29 30 58],:).'; end
        traces = {s.CurrentSensor1.Current_Sensor.I.series, ...
            s.WF1_Ip_return.Current_Sensor.I.series, ...
            s.WF1_Is_port.Current_Sensor.I.series, ...
            s.WF1_Is_return.Current_Sensor.I.series};
        iterm = zeros(numel(t),4);
        for k = 1:4
            tk = time(traces{k});
            assert(numel(tk)==numel(t) && max(abs(tk(:)-t(:)))<1e-12);
            iterm(:,k) = values(traces{k},'A');
        end
        gp = out.get('wf1_tps_gates_p'); gs = out.get('wf1_tps_gates_s');
        assert(numel(t)==16001 && all(isfinite([vterm(:);iterm(:)])));
        writematrix([t(:) vterm iterm],fullfile(root,[mode '_80us.csv']));
        writematrix([gp.time(:) squeeze(gp.signals.values)], ...
            fullfile(root,[mode '_gates_p.csv']));
        writematrix([gs.time(:) squeeze(gs.signals.values)], ...
            fullfile(root,[mode '_gates_s.csv']));
        save(fullfile(root,[mode '_80us.mat']),'t','vterm','iterm', ...
            'gp','gs','inner_shift_s','deadtime_s','-v7.3');
        fprintf('WF1_LAB48_OK mode=%s n=%d end=%.12g\n',mode,numel(t),t(end));
    catch ex
        fprintf(2,'WF1_LAB48_FAIL mode=%s %s\n',mode, ...
            getReport(ex,'extended','hyperlinks','off'));
        rethrow(ex);
    end
end
