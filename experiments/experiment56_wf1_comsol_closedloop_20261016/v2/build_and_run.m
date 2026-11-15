function build_and_run()
root = fileparts(mfilename('fullpath'));
cd(root); addpath(root,'-begin');
mdl = 'DAB_PowerCircuit'; top = 'DualActiveBridgePlant_CurrentCnt';
load_system('wf1comsol_lib'); load_system(mdl); load_system(top);
assert(strcmp(which([mdl '.slx']),fullfile(root,[mdl '.slx'])));
assignin('base','L_wf1',readmatrix('L.csv'));
assignin('base','R_wf1',readmatrix('R.csv'));
craw=readmatrix('Cnode.csv'); epsF=1e-14;
assignin('base','Cnode_wf1',craw+epsF*eye(10));
fprintf('WF1_CAP_REG_F %.12g relative_trace %.12g\n',epsF,10*epsF/trace(craw));
lib = find_system('wf1comsol_lib','SearchDepth',2,'Type','Block');
li = find(contains(lib,'Full 8x8 reciprocal'),1);
ci = find(contains(lib,'Exact reciprocal'),1);
assert(~isempty(li) && ~isempty(ci),'Compiled component blocks missing');

% Preserve the original DAB's 35 uH external series inductor.
delete_block([mdl '/Ideal Transformer']);
ind = [mdl '/WF1_COMSOL_L8']; cap = [mdl '/WF1_COMSOL_C10'];
add_block(lib{li},ind,'Position',[670 370 910 690]);
add_block(lib{ci},cap,'Position',[1030 390 1180 710]);
set_param(ind,'R','R_wf1','L','L_wf1');
set_param(cap,'C','Cnode_wf1');
lh = get_param(ind,'PortHandles'); ch = get_param(cap,'PortHandles');
assert(numel(lh.LConn)==16 && numel(ch.LConn)==11,'Unexpected port count');
w = lh.LConn;
for k=1:3, add_line(mdl,w(2*k),w(2*k+1),'autorouting','on'); end
for k=5:7, add_line(mdl,w(2*k),w(2*k+1),'autorouting','on'); end
nodes = [w(1),w(2),w(4),w(6),w(8),w(9),w(10),w(12),w(14),w(16)];
for k=1:10,add_line(mdl,ch.LConn(k),nodes(k),'autorouting','on');end

ll = get_param([mdl '/Ll1'],'PortHandles');
vp = get_param([mdl '/Vpinv'],'PortHandles');
vs = get_param([mdl '/Vsinv'],'PortHandles');
bs = get_param([mdl '/2ndFullBridge'],'PortHandles');
add_line(mdl,ll.RConn(1),nodes(1),'autorouting','on');
add_line(mdl,vp.RConn(1),nodes(5),'autorouting','on');
add_line(mdl,vs.RConn(1),nodes(10),'autorouting','on');

% Put an independent sensor in series with the secondary bridge port.
is = [mdl '/WF1_Is_port'];
add_block([mdl '/CurrentSensor1'],is,'Position',[1200 340 1260 390]);
sh = get_param(is,'PortHandles');
assert(get_param(bs.RConn(1),'Line')~=-1,'Secondary bridge port disconnected');
delete_line(get_param(bs.RConn(1),'Line'));
add_line(mdl,bs.RConn(1),sh.LConn(1),'autorouting','on');
add_line(mdl,sh.RConn(1),vs.LConn(1),'autorouting','on');
add_line(mdl,sh.RConn(1),nodes(6),'autorouting','on');

refs = find_system(mdl,'SearchDepth',1,'Name','Electrical Reference1');
assert(numel(refs)==1,'Chassis reference not found');
rh=get_param(refs{1},'PortHandles');
rp=[rh.LConn(:);rh.RConn(:)];
add_line(mdl,ch.LConn(11),rp(1),'autorouting','on');
for k=1:11,assert(get_param(ch.LConn(k),'Line')~=-1,'C terminal not wired');end
save_system(mdl);
fprintf('WF1_MODEL_SAVED %s\n',which([mdl '.slx']));
set_param(top,'Solver','ode15s','SimscapeLogType','all','SimscapeLogToSDI','off','MaxStep','5e-9','MinStep','1e-15');
fprintf('WF1_SIM_START stop=1.6e-5 maxstep=5e-9\n');
try
    out=sim(top,'StopTime','1.6e-5');
    assert(~isempty(out.tout) && out.tout(end)>=1.6e-5-1e-12);
    fprintf('WF1_SIM_OK points=%d end=%.12g\n',numel(out.tout),out.tout(end));
    s=out.simlog.DAB_PowerCircuit;
    tp=s.Vpinv.Voltage_Sensor.V.series.time;
    vp=s.Vpinv.Voltage_Sensor.V.series.values('V');
    vs=s.Vsinv.Voltage_Sensor.V.series.values('V');
    ip=s.CurrentSensor1.Current_Sensor.I.series.values('A');
    is=s.WF1_Is_port.Current_Sensor.I.series.values('A');
    assert(numel(tp)==numel(vp) && numel(tp)==numel(vs));
    assert(numel(tp)==numel(ip) && numel(tp)==numel(is));
    assert(all(isfinite([vp(:);vs(:);ip(:);is(:)])));
    save(fullfile(root,'closedloop_16us_ports.mat'),'tp','vp','vs','ip','is','epsF','-v7.3');
    fprintf('WF1_PORTS_SAVED n=%d vp=[%.8g,%.8g] vs=[%.8g,%.8g] ip=[%.8g,%.8g] is=[%.8g,%.8g]\n', ...
      numel(tp),min(vp),max(vp),min(vs),max(vs),min(ip),max(ip),min(is),max(is));
catch ex
    fprintf(2,'WF1_SIM_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end
end
