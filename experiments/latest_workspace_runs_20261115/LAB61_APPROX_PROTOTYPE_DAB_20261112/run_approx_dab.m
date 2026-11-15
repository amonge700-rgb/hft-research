% Approximate 28:28 prototype under the existing normal SPS DAB operating point.
outdir = fileparts(mfilename('fullpath'));
source = 'D:\HFT_WORKSPACE_ALIAS\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB38_FOUR_CURRENT_DAB_20261026';
assert(isfolder(source));
cd(source); addpath(source, '-begin');
load_system('wf1iw_lib');
load_system('DAB_PowerCircuit');
top = 'DualActiveBridgePlant_CurrentCnt';
load_system(top);

L = readmatrix(fullfile(source, 'LAB30_L56_100KHZ_20261020.csv'));
R = readmatrix(fullfile(source, 'LAB30_R56_100KHZ_20261020.csv'));
C = readmatrix(fullfile(outdir, 'Cnode_approx_58x58_F.csv'));
assert(isequal(size(L), [56 56]) && isequal(size(R), [56 56]) && isequal(size(C), [58 58]));
L_wf1 = (L + L.')/2;
R_wf1 = (R + R.')/2;
epsF = 1e-14;
Cnode_wf1 = (C + C.')/2 + epsF*eye(58);
Fsw = 100000;
Tsw = 1/Fsw;
Tlpf = 1/(2*pi*Fsw/10);

solver = [top sprintf('/Solver\nConfiguration')];
set_param(solver, 'UseLocalSolver', 'on', ...
    'LocalSolverChoice', 'NE_BACKWARD_EULER_ADVANCER', ...
    'LocalSolverSampleTime', '5e-9');
set_param(top, 'Solver', 'ode15s', 'MinStep', 'auto', 'MaxStep', '1e-8', ...
    'RelTol', '1e-3', 'SimscapeLogType', 'all', 'SimscapeLogToSDI', 'off');

fprintf('LAB61_APPROX_DAB_START stop=8e-5 Fsw=%g\n', Fsw);
try
    out = sim(top, 'StopTime', '8e-5');
    assert(~isempty(out.tout) && out.tout(end) >= 8e-5-1e-12);
    s = out.simlog.DAB_PowerCircuit;
    v = s.WF1_IW58_C.v.series;
    t = time(v); raw = values(v, 'V');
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
        tk = time(traces{k});
        assert(numel(tk) == numel(t) && max(abs(tk(:)-t(:))) < 1e-12);
        iterm(:, k) = values(traces{k}, 'A');
    end
    assert(all(isfinite([vterm(:); iterm(:)])));
    save(fullfile(outdir, 'approx_dab_80us.mat'), 't', 'vterm', 'iterm', 'epsF', '-v7.3');
    writematrix([t(:) vterm iterm], fullfile(outdir, 'approx_dab_80us.csv'));

    last = t >= t(end)-Tsw;
    vdp = vterm(last,1)-vterm(last,2);
    vds = vterm(last,3)-vterm(last,4);
    idp = 0.5*(iterm(last,1)-iterm(last,2));
    ids = 0.5*(iterm(last,3)-iterm(last,4));
    summary.status = 'COMPLETED';
    summary.samples = numel(t);
    summary.stop_time_s = t(end);
    summary.switching_frequency_Hz = Fsw;
    summary.primary_diff_voltage_rms_V = rms(vdp);
    summary.secondary_diff_voltage_rms_V = rms(vds);
    summary.primary_diff_current_rms_A = rms(idp);
    summary.secondary_diff_current_rms_A = rms(ids);
    summary.primary_diff_voltage_peak_V = max(abs(vdp));
    summary.secondary_diff_voltage_peak_V = max(abs(vds));
    summary.primary_port_power_W = mean(vdp.*idp);
    summary.secondary_port_power_W = mean(vds.*ids);
    summary.max_abs_terminal_voltage_V = max(abs(vterm(last,:)), [], 'all');
    summary.max_abs_terminal_current_A = max(abs(iterm(last,:)), [], 'all');
    fid = fopen(fullfile(outdir, 'simulation_summary.json'), 'w');
    fwrite(fid, jsonencode(summary, 'PrettyPrint', true)); fclose(fid);
    fprintf('LAB61_APPROX_DAB_OK n=%d Pp=%.6g Ps=%.6g Vrms=[%.6g %.6g] Irms=[%.6g %.6g]\n', ...
        numel(t), summary.primary_port_power_W, summary.secondary_port_power_W, ...
        summary.primary_diff_voltage_rms_V, summary.secondary_diff_voltage_rms_V, ...
        summary.primary_diff_current_rms_A, summary.secondary_diff_current_rms_A);
    bdclose('all');
catch ex
    fid = fopen(fullfile(outdir, 'simulation_failed.txt'), 'w');
    fprintf(fid, '%s\n', getReport(ex, 'extended', 'hyperlinks', 'off')); fclose(fid);
    fprintf(2, 'LAB61_APPROX_DAB_FAIL %s\n', getReport(ex, 'extended', 'hyperlinks', 'off'));
    bdclose('all');
    rethrow(ex);
end
