% Isolated function calls; no original main script is executed.
task_root = fileparts(mfilename('fullpath'));
source_root = fullfile('D:\高频变压器\任富强老师代码','19.09.06.论文第34章相关');
addpath(source_root,'-begin');
assert(strcmp(which('DoubMatrGen'),fullfile(source_root,'DoubMatrGen.m')));
assert(strcmp(which('TransMatrGen'),fullfile(source_root,'TransMatrGen.m')));
assert(strcmp(which('SimulDPAO'),fullfile(source_root,'SimulDPAO.m')));
HWinding=10; LWinding=10;
m=[180e-6;65e-6]; Ck=[13e-12;26e-12]; Cg=[3000e-12;5000e-12;3000e-12];
r=[1.2;.5]; Gk=[0;0]; Gg=[0;0;0];
A=TransMatrGen(HWinding,LWinding);
[L,C,R,G]=DoubMatrGen(m,Ck,Cg,r,Gk,Gg,HWinding,LWinding,1);
Freq=[1e3,1e5,1e6];
[HDPA,U,I,SensiCg]=SimulDPAO(R,C,L,G,Freq,A,HWinding,LWinding,m,Ck,Cg,r);
if ~isfolder(fullfile(task_root,'results')), mkdir(fullfile(task_root,'results')); end
save(fullfile(task_root,'results','ren_original.mat'),'A','L','C','R','G','Freq','HDPA','U','I','SensiCg','-v7');
fprintf('EXP051 isolated Ren fixture exported; original package unchanged.\n');
