function retry_solver()
root=fileparts(mfilename('fullpath'));cd(root);addpath(root,'-begin');
assignin('base','L_wf1',readmatrix('L.csv'));
assignin('base','R_wf1',readmatrix('R.csv'));
assignin('base','Cnode_wf1',readmatrix('Cnode.csv'));
load_system('wf1comsol_lib');load_system('DualActiveBridgePlant_CurrentCnt');
top='DualActiveBridgePlant_CurrentCnt';
set_param(top,'Solver','ode15s','MaxStep','5e-9', ...
 'SimscapeLogType','all','SimscapeLogToSDI','off');
fprintf('WF1_ODE15S_START\n');
try
 out=sim(top,'StopTime','2e-6');
 fprintf('WF1_ODE15S_OK points=%d end=%.12g\n',numel(out.tout),out.tout(end));
 save(fullfile(root,'closedloop_2us.mat'),'out','-v7.3');
catch ex
 fprintf(2,'WF1_ODE15S_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
 rethrow(ex);
end
end
