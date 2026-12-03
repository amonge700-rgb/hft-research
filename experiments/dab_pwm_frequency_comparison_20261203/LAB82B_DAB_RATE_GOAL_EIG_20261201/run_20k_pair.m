% LAB82B: only two closed-loop 20 kHz cases on the archived IW 56-turn teacher.
% Run in a dedicated MATLAB batch process; never write the archived LAB38 models.
target = fileparts(mfilename('fullpath'));
source = fullfile(fileparts(target), 'hft-worktrees', 'experiments', 'experiments', ...
    'workflow1_port_online_identification_20260923', 'LAB38_FOUR_CURRENT_DAB_20261026');
models = {'wf1iw_lib.slx', 'DAB_PowerCircuit.slx', 'DualActiveBridgePlant_CurrentCnt.slx', ...
    'FullBridge.slx', 'GateDriver.slx', 'PulseGenerator.slx', 'DAB_DesignSheet.mlx', '+wf1iw'};
stage = fullfile(target, 'sim_model_20k');
assert(isfolder(source), 'Archived LAB38 directory not found.');
assert(~isfolder(stage), 'Run directory already exists; preserve prior logs and models.');
assert(~isfile(fullfile(target, 'H0_20k.csv')) && ~isfile(fullfile(target, 'H2_20k.csv')), ...
    'Refusing to replace existing case results.');
[ok, message] = mkdir(stage);
assert(ok, '%s', message);
for j = 1:numel(models)
    [ok, message] = copyfile(fullfile(source, models{j}), fullfile(stage, models{j}));
    assert(ok, '%s', message);
end
cd(stage);
addpath(stage, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
top = 'DualActiveBridgePlant_CurrentCnt';
load_system(top);
assert(strcmpi(which('DAB_PowerCircuit.slx'), fullfile(stage, 'DAB_PowerCircuit.slx')), ...
    'Referenced power circuit was not resolved from the staged model.');
assert(strcmpi(which('PulseGenerator.slx'), fullfile(stage, 'PulseGenerator.slx')), ...
    'Referenced PWM generator was not resolved from the staged model.');

L = readmatrix(fullfile(source, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(source, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(source, 'LAB29_CNODE_IW56_20261020.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
L_wf1 = (L + L.')/2;
R_wf1 = (R + R.')/2;
epsF = 1e-14;
Cnode_wf1 = (C + C.')/2 + epsF*eye(58);
Fsw = 20000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);
local_dt = 5e-9;
periods = 8;
stop_s = periods*Tsw;
nper = round(Tsw/local_dt);

reference = [top '/Sine Wave'];
assert(strcmp(get_param(reference, 'Amplitude'), '8'));
assert(strcmp(get_param(reference, 'Frequency'), '2*pi*20'));
assert(str2double(get_param(reference, 'Phase')) == 0);
assert(str2double(get_param(reference, 'Bias')) == 0);
assert(strcmp(get_param(reference, 'SampleTime'), 'Tsw'));
% Match the command held in archived H0/H2 during [70 us,80 us), not the earlier ramp.
ref_archive_t = 70e-6;
ref_current_A = 8*sin(2*pi*20*ref_archive_t);
set_param(reference, 'Amplitude', '0', 'Bias', sprintf('%.17g', ref_current_A));

solver_block = [top sprintf('/Solver\nConfiguration')];
set_param(solver_block, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', 'LocalSolverSampleTime', '5e-9');
set_param(top, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', '1e-8', ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');
bus = 'DAB_PowerCircuit/DC Voltage Source1';
assert(strcmp(get_param(bus, 'v0'), 'Vout'));
cases = {'H0_20k', 'H2_20k'};
bus_expression = {'Vout', '1.1*Vout'};
bus_factor = [1, 1.1];

for k = 1:numel(cases)
    case_name = cases{k};
    set_param(bus, 'v0', bus_expression{k});
    fprintf('LAB82B_START %s Fsw=%g stop=%g local_dt=%g Ipref=%.9g secondary_bus=%s\n', ...
        case_name, Fsw, stop_s, local_dt, ref_current_A, get_param(bus, 'v0'));
    timer = tic;
    try
        out = sim(top, 'StopTime', sprintf('%.17g', stop_s));
        assert(~isempty(out.tout) && out.tout(end) >= stop_s-1e-12, 'Simulation ended prematurely.');
        s = out.simlog.DAB_PowerCircuit;
        v = s.WF1_IW58_C.v.series;
        t = v.time;
        t = t(:);
        assert(numel(t) == periods*nper+1, 'Unexpected 20 kHz sample count: %d', numel(t));
        assert(abs(t(1)) < 1e-12 && abs(t(end)-stop_s) < 1e-12, 'Unexpected export time span.');
        assert(max(abs(diff(t)-local_dt)) < 1e-12, 'Export is not uniformly sampled at 5 ns.');
        raw = v.values('V');
        if size(raw,1) == numel(t)
            vterm = raw(:, [1 29 30 58]);
        else
            assert(size(raw,2) == numel(t));
            vterm = raw([1 29 30 58], :).';
        end
        traces = {s.CurrentSensor1.Current_Sensor.I.series, ...
            s.WF1_Ip_return.Current_Sensor.I.series, ...
            s.WF1_Is_port.Current_Sensor.I.series, ...
            s.WF1_Is_return.Current_Sensor.I.series};
        iterm = zeros(numel(t), 4);
        for j = 1:4
            tj = traces{j}.time;
            assert(numel(tj) == numel(t) && max(abs(tj(:)-t)) < 1e-12);
            iterm(:,j) = traces{j}.values('A');
        end
        assert(all(isfinite([vterm(:); iterm(:)])));

        prev = numel(t)-2*nper:numel(t)-nper-1;
        last = numel(t)-nper:numel(t)-1;
        vdm = vterm(:, [1 3])-vterm(:, [2 4]);
        idm = (iterm(:, [1 3])-iterm(:, [2 4]))/2;
        icm = iterm(:, [1 3])+iterm(:, [2 4]);
        diagnostics = [vterm iterm vdm idm icm];
        now_rms = sqrt(mean(diagnostics(last,:).^2, 1));
        old_rms = sqrt(mean(diagnostics(prev,:).^2, 1));
        summary = struct('case_name', case_name, 'source_model', 'LAB38 IW 56 turn', ...
            'switching_frequency_Hz', Fsw, 'sample_interval_s', local_dt, ...
            'sample_count', numel(t), 'stop_time_s', t(end), ...
            'time_window_s', [t(last(1)), t(end)], ...
            'secondary_bus_factor', bus_factor(k), ...
            'reference_current_A', ref_current_A, 'archived_reference_sample_s', ref_archive_t, ...
            'magnetic_RL_extraction_frequency_Hz', 100000, 'simulation_seconds', toc(timer));
        summary.csv_columns = {'t_s','vp_plus_V','vp_minus_V','vs_plus_V','vs_minus_V', ...
            'ip_plus_A','ip_minus_A','is_plus_A','is_minus_A'};
        summary.diagnostic_columns = [summary.csv_columns(2:end), ...
            {'vdp_V','vds_V','idp_A','ids_A','iCMp_A','iCMs_A'}];
        summary.last_rms = now_rms;
        summary.last_abs_peak = max(abs(diagnostics(last,:)), [], 1);
        summary.rms_repeat_rel_delta = abs(now_rms-old_rms)./max(now_rms, eps);
        summary.waveform_repeat_rel_l2 = vecnorm(diagnostics(last,:)-diagnostics(prev,:))...
            ./max(vecnorm(diagnostics(last,:)), eps);
        summary.last_differential_power_W = mean(vdm(last,:).*idm(last,:), 1);
        summary.last_four_terminal_summed_power_W = mean(sum(vterm(last,:).*iterm(last,:),2));
        csvtemp = fullfile(target, [case_name '.part.csv']);
        writematrix([t vterm iterm], csvtemp);
        [ok, message] = movefile(csvtemp, fullfile(target, [case_name '.csv']));
        assert(ok, '%s', message);
        fid = fopen(fullfile(target, [case_name '_summary.json']), 'w');
        assert(fid ~= -1, 'Cannot write case summary.');
        fprintf(fid, '%s\n', jsonencode(summary));
        fclose(fid);
        fprintf('LAB82B_OK %s n=%d sim=%.3fs last_wave_repeat_voltage=%.6g current=%.6g\n', ...
            case_name, numel(t), summary.simulation_seconds, ...
            max(summary.waveform_repeat_rel_l2(1:4)), max(summary.waveform_repeat_rel_l2(5:8)));
        clear out s;
    catch ex
        info = getReport(ex, 'extended', 'hyperlinks', 'off');
        fid = fopen(fullfile(target, [case_name '_failed.txt']), 'w');
        if fid ~= -1
            fprintf(fid, '%s\n', info);
            fclose(fid);
        end
        fprintf(2, 'LAB82B_FAIL %s\n%s\n', case_name, info);
        bdclose('all');
        rethrow(ex);
    end
end
bdclose('all');
