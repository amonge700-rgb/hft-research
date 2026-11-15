% Prespecified TPS holdout: secondary bus 300 -> 330 V; no refit or new shift.
root = fileparts(mfilename('fullpath'));
cd(root); addpath(root,'-begin');
load_system('wf1iw_lib'); load_system('DAB_PowerCircuit');
pg='PulseGenerator'; top='DualActiveBridgePlant_CurrentCnt';
load_system(pg); load_system(top);
assert(strcmp(which('PulseGenerator.slx'),fullfile(root,'PulseGenerator.slx')));
assert(getSimulinkBlockHandle([pg '/WF1_DeadTime_P']) ~= -1);
assert(getSimulinkBlockHandle([pg '/WF1_DeadTime_S']) ~= -1);
assert(strcmp(get_param([pg '/PrimaryLeg2DelayTime'],'Value'),'Tsw/4 + inner_shift_s'));
assert(strcmp(get_param([pg '/SecondaryLeg2Offset'],'Value'),'inner_shift_s'));

L=readmatrix(fullfile(root,'LAB30_L56_100KHZ_20261020.csv'));
R=readmatrix(fullfile(root,'LAB30_R56_100KHZ_20261020.csv'));
C=readmatrix(fullfile(root,'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L),[56 56]) && isequal(size(R),[56 56]) && isequal(size(C),[58 58]));
L_wf1=(L+L.')/2; R_wf1=(R+R.')/2;
epsF=1e-14; Cnode_wf1=(C+C.')/2 + epsF*eye(58);
Fsw=100000; Tsw=1/Fsw; Tlpf=1/(2*pi*Fsw/10);
deadtime_s=100e-9; inner_shift_s=1e-6;
ref=[top '/Sine Wave'];
assert(str2double(get_param(ref,'Amplitude'))==2);
set_param(ref,'Amplitude','2.5','Phase','pi/2');
bus='DAB_PowerCircuit/DC Voltage Source1';
assert(strcmp(get_param(bus,'v0'),'Vout'));
set_param(bus,'v0','1.1*Vout');
solver=[top sprintf('/Solver\nConfiguration')];
set_param(solver,'UseLocalSolver','on','LocalSolverChoice', ...
    'NE_BACKWARD_EULER_ADVANCER','LocalSolverSampleTime','5e-9');
set_param(top,'Solver','ode15s','MinStep','auto','MaxStep','1e-8', ...
    'RelTol','1e-3','SimscapeLogType','all','SimscapeLogToSDI','off');

fprintf('WF1_LAB48_HOLDOUT_START mode=tps_bus110 shift=%g deadtime=%g ref=2.5\n', ...
    inner_shift_s,deadtime_s);
try
    out=sim(top,'StopTime','8e-5');
    s=out.simlog.DAB_PowerCircuit;
    vs=s.WF1_IW58_C.v.series;
    t=time(vs); raw=values(vs,'V');
    if size(raw,1)==numel(t), vterm=raw(:,[1 29 30 58]);
    else, assert(size(raw,2)==numel(t)); vterm=raw([1 29 30 58],:).'; end
    traces={s.CurrentSensor1.Current_Sensor.I.series, ...
        s.WF1_Ip_return.Current_Sensor.I.series, ...
        s.WF1_Is_port.Current_Sensor.I.series, ...
        s.WF1_Is_return.Current_Sensor.I.series};
    iterm=zeros(numel(t),4);
    for k=1:4
        tk=time(traces{k});
        assert(numel(tk)==numel(t) && max(abs(tk(:)-t(:)))<1e-12);
        iterm(:,k)=values(traces{k},'A');
    end
    gp=out.get('wf1_tps_gates_p'); gs=out.get('wf1_tps_gates_s');
    assert(numel(t)==16001 && all(isfinite([vterm(:);iterm(:)])));
    writematrix([t(:) vterm iterm],fullfile(root,'tps_bus110_80us.csv'));
    writematrix([gp.time(:) gp.signals.values],fullfile(root,'tps_bus110_gates_p.csv'));
    writematrix([gs.time(:) gs.signals.values],fullfile(root,'tps_bus110_gates_s.csv'));
    save(fullfile(root,'tps_bus110_80us.mat'),'t','vterm','iterm', ...
        'gp','gs','inner_shift_s','deadtime_s','-v7.3');
    fprintf('WF1_LAB48_HOLDOUT_OK n=%d end=%.12g\n',numel(t),t(end));
catch ex
    fprintf(2,'WF1_LAB48_HOLDOUT_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end
