% LAB52: 12 closed-loop Simscape anchors for route-A selector validation.
lab_dir = fileparts(mfilename('fullpath'));
model_dir = 'D:\高频变压器\wf1_classic_3c_closedloop_20261022\model';
source_model = fullfile(model_dir, 'DAB_PowerCircuit.slx');
before = dir(source_model);
cd(model_dir); addpath(model_dir, '-begin');
run(fullfile(model_dir, 'DAB_DesignSheet.mlx'));
load_system('FullBridge'); load_system('GateDriver'); load_system('PulseGenerator');
load_system('DAB_PowerCircuit');
mdl = 'DualActiveBridgePlant_CurrentCnt'; load_system(mdl);
assert(strcmp(which('DAB_PowerCircuit.slx'), source_model));
for name = {'WF1_Cp','WF1_Cs','WF1_Cps','WF1_Is_port','WF1_Vps'}
    assert(getSimulinkBlockHandle(['DAB_PowerCircuit/' name{1}]) > 0);
end

Fsw = 100000; Tsw = 1/Fsw; Tlpf = 1/(2*pi*Fsw/10); %#ok<NASGU>
dt = 5e-9; stop_s = 80e-6;
solver_block = [mdl sprintf('/Solver\nConfiguration')];
set_param(solver_block, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', num2str(dt,17));
set_param(mdl, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', num2str(dt,17), ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');

nominal_pF = [5.31 215.59 28.36];
cap_scale = [1 1 1; 0.85 1.15 0.90; 1.15 0.85 1.10];
wp_amp = [8 4 2 4]; wp_phase = [0 0 pi/2 pi/2]; wp_bias = zeros(1,4);
wp_name = {'forward_8A','forward_4A','phase90_2A','phase90_4A'};
records = repmat(struct('id','','workpoint','','Cp_pF',0,'Cs_pF',0,'Cps_pF',0, ...
    'amplitude_A',0,'phase_rad',0,'bias_A',0,'rows',0,'csv',''), 12, 1);

fprintf('LAB52_START configs=12 dt=%.12g stop=%.12g\n', dt, stop_s);
set_param([mdl '/Sine Wave'], 'Bias', '0');
cfg = 0;
for ci = 1:size(cap_scale,1)
    caps_pF = nominal_pF .* cap_scale(ci,:);
    set_param('DAB_PowerCircuit/WF1_Cp', 'c', sprintf('%.17g', caps_pF(1)*1e-12));
    set_param('DAB_PowerCircuit/WF1_Cs', 'c', sprintf('%.17g', caps_pF(2)*1e-12));
    set_param('DAB_PowerCircuit/WF1_Cps', 'c', sprintf('%.17g', caps_pF(3)*1e-12));
    for wi = 1:4
        cfg = cfg + 1;
        set_param([mdl '/Sine Wave'], 'Amplitude', sprintf('%.17g',wp_amp(wi)), ...
            'Phase', sprintf('%.17g',wp_phase(wi)));
        fprintf('LAB52_CONFIG_START id=%02d wp=%s caps_pF=[%.9g %.9g %.9g]\n', ...
            cfg, wp_name{wi}, caps_pF);
        out = sim(mdl, 'StopTime', num2str(stop_s,17));
        assert(~isempty(out.tout) && out.tout(end) >= stop_s-1e-12);
        s = out.simlog.DAB_PowerCircuit;
        p = s.Vpinv.Voltage_Sensor.V.series; q = s.Vsinv.Voltage_Sensor.V.series;
        x = s.WF1_Vps.Voltage_Sensor.V.series;
        a = s.CurrentSensor1.Current_Sensor.I.series; b = s.WF1_Is_port.Current_Sensor.I.series;
        t = (50e-6:dt:80e-6).';
        vp = interp_unique(p.time, p.values('V'), t);
        vs = interp_unique(q.time, q.values('V'), t);
        vps = interp_unique(x.time, x.values('V'), t);
        ip = interp_unique(a.time, a.values('A'), t);
        is = interp_unique(b.time, b.values('A'), t);
        data = [t vp vs vps ip is];
        assert(isequal(size(data), [6001 6]) && all(isfinite(data(:))));
        id = sprintf('cfg_%02d', cfg); csv_name = [id '.csv'];
        writematrix(data, fullfile(lab_dir, csv_name));
        records(cfg) = struct('id',id,'workpoint',wp_name{wi}, ...
            'Cp_pF',caps_pF(1),'Cs_pF',caps_pF(2),'Cps_pF',caps_pF(3), ...
            'amplitude_A',wp_amp(wi),'phase_rad',wp_phase(wi),'bias_A',wp_bias(wi), ...
            'rows',size(data,1),'csv',csv_name);
        fprintf('LAB52_CONFIG_OK id=%02d rows=%d\n', cfg, size(data,1));
    end
end

after = dir(source_model);
assert(before.bytes == after.bytes && before.datenum == after.datenum);
manifest = struct('experiment','LAB52_A_MATLAB_ANCHORS_20261105', ...
    'matlab_version',version,'source_model',source_model,'source_model_bytes',before.bytes, ...
    'source_model_datenum_before',before.datenum,'source_model_datenum_after',after.datenum, ...
    'sample_dt_s',dt,'stop_s',stop_s,'export_start_s',50e-6,'records',records);
fid = fopen(fullfile(lab_dir,'ANCHOR_MANIFEST.json'),'w'); assert(fid>0);
fprintf(fid,'%s\n',jsonencode(manifest)); fclose(fid);
fprintf('LAB52_OK configs=%d\n', cfg);
close_system(mdl,0); close_system('DAB_PowerCircuit',0); close_system('PulseGenerator',0);
close_system('GateDriver',0); close_system('FullBridge',0);

function y = interp_unique(t,x,tgrid)
    [tu,idx] = unique(t(:),'last'); xu = x(idx);
    assert(numel(tu)>2 && all(diff(tu)>0));
    y = interp1(tu,xu,tgrid,'linear','extrap'); y = y(:);
end

