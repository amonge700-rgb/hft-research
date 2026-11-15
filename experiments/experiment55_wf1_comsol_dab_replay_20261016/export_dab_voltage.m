% Read only the archived EXP-054 DAB voltage sensor records; do not call sim().
source = 'C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_refswitch_workcopy_20261016/wf1_refswitch_80us_20261016.mat';
target = 'C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_comsol_dab_replay_20261016';
load(source,'out');
node = out.simlog.DAB_PowerCircuit;
names = {'Vpinv','Vsinv'};
for k = 1:2
    series = node.(names{k}).Voltage_Sensor.V.series;
    t = series.time;
    v = series.values('V');
    data = [t(:), v(:)];
    assert(size(data,2)==2 && all(isfinite(data(:))) && all(diff(data(:,1))>=0));
    writematrix(data,fullfile(target,[names{k} '.csv']));
    fprintf('EXPORTED %s n=%d t_end=%.12g range=[%.9g,%.9g]\n',names{k},size(data,1),data(end,1),min(data(:,2)),max(data(:,2)));
end
