% Extended IW+OW teacher, same model/control as LAB61/LAB67B.
% Set mode='H0'|'H2'|'H3' in -batch before run. No .slx is saved.
if ~exist('mode','var'), mode = 'H0'; end
assert(any(strcmp(mode,{'H0','H2','H3'})));
outdir = fileparts(mfilename('fullpath'));
source = 'D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB38_FOUR_CURRENT_DAB_20261026';
lab61 = 'D:\高频变压器\LAB61_APPROX_PROTOTYPE_DAB_20261112';
assert(isfolder(source) && isfolder(lab61));
cd(source); addpath(source,'-begin');
load_system('wf1iw_lib'); load_system('DAB_PowerCircuit');
top = 'DualActiveBridgePlant_CurrentCnt'; load_system(top);
L = readmatrix(fullfile(source,'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(source,'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(lab61,'Cnode_approx_58x58_F.csv'));
assert(isequal(size(L),[56 56]) && isequal(size(R),[56 56]) && isequal(size(C),[58 58]));
L_wf1 = (L+L.')/2; R_wf1 = (R+R.')/2;
epsF = 1e-14; Cnode_wf1 = (C+C.')/2 + epsF*eye(58);
Fsw = 100000; Tsw = 1/Fsw; Tlpf = 1/(2*pi*Fsw/10);
ref = [top '/Sine Wave']; bus = 'DAB_PowerCircuit/DC Voltage Source1';
assert(str2double(get_param(ref,'Amplitude')) == 8);
assert(str2double(get_param(ref,'Phase')) == 0);
assert(strcmp(get_param(bus,'v0'),'Vout'));
switch mode
    case 'H2'
        set_param(bus,'v0','1.1*Vout');
    case 'H3'
        set_param(ref,'Amplitude','2','Phase','pi/2');
end
solver = [top sprintf('/Solver\nConfiguration')];
set_param(solver,'UseLocalSolver','on','LocalSolverChoice','NE_BACKWARD_EULER_ADVANCER','LocalSolverSampleTime','5e-9');
set_param(top,'Solver','ode15s','MinStep','auto','MaxStep','1e-8','RelTol','1e-3', ...
    'SimscapeLogType','all','SimscapeLogToSDI','off');
fprintf('LAB68B_START mode=%s stop=1.6e-4 Fsw=%g\n',mode,Fsw);
try
    out = sim(top,'StopTime','1.6e-4');
    assert(~isempty(out.tout) && out.tout(end) >= 1.6e-4-1e-12);
    ss = out.simlog.DAB_PowerCircuit;
    vs = ss.WF1_IW58_C.v.series;
    t = time(vs); raw = values(vs,'V');
    if size(raw,1) == numel(t)
        vterm = raw(:,[1 29 30 58]);
    else
        assert(size(raw,2) == numel(t));
        vterm = raw([1 29 30 58],:).';
    end
    traces = {ss.CurrentSensor1.Current_Sensor.I.series, ...
        ss.WF1_Ip_return.Current_Sensor.I.series, ...
        ss.WF1_Is_port.Current_Sensor.I.series, ...
        ss.WF1_Is_return.Current_Sensor.I.series};
    iterm = zeros(numel(t),4);
    for j = 1:4
        tj = time(traces{j});
        assert(numel(tj) == numel(t) && max(abs(tj(:)-t(:))) < 1e-12);
        iterm(:,j) = values(traces{j},'A');
    end
    assert(numel(t) == 32001 && all(isfinite([vterm(:);iterm(:)])));
    writematrix([t(:) vterm iterm],fullfile(outdir,[mode '_160us.csv']));
    save(fullfile(outdir,[mode '_160us.mat']),'t','vterm','iterm','mode','epsF','-v7.3');
    fprintf('LAB68B_OK mode=%s n=%d\n',mode,numel(t));
catch ex
    fid = fopen(fullfile(outdir,[mode '_failed.txt']),'w');
    fprintf(fid,'%s\n',getReport(ex,'extended','hyperlinks','off')); fclose(fid);
    fprintf(2,'LAB68B_FAIL mode=%s %s\n',mode,getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end
