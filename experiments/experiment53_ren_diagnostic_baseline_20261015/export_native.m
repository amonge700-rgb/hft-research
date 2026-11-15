% Original V11 helpers only; do not execute the interactive main script.
source_root='D:\高频变压器\任富强老师代码\~迭代算法整理及判据计算\IterationAftGALV11ForLunWen53';
addpath(source_root,'-begin');
functions_used={'MatrGenForDPA','Trans','SimulForDPA','MDIFreMulti','seDH0','ParaSecDete','LocalParaManual','GenInvMat'};
for idx=1:numel(functions_used)
    assert(strcmp(which(functions_used{idx}),fullfile(source_root,[functions_used{idx},'.m'])));
end
EleNum=7;
candidate_names={'GNIA最优7单元参数.xlsx','GA最优7单元同参数.xlsx'};
candidate_minima=zeros(2,3); selected_source='';
for candidate=1:2
    data=xlsread(fullfile(source_root,candidate_names{candidate}),1,'','basic');
    initial=data(:,1); initial=initial(~isnan(initial));
    [R,C,L]=MatrGenForDPA(initial,EleNum);
    candidate_minima(candidate,:)=[min(eig(R)),min(eig(C)),min(eig(L))];
    if all(candidate_minima(candidate,:)>0)
        selected_source=candidate_names{candidate}; break;
    end
end
assert(~isempty(selected_source),'Neither original nominal candidate is positive definite.');
A=Trans(EleNum); G=zeros(EleNum+1);
full_parameters=[diag(R);-diag(C,1);sum(C,2);diag(L)];
for i=1:EleNum-1
    for j=i+1:EleNum
        full_parameters(end+1,1)=L(i,j);
    end
end
[rr,cc,ll]=MatrGenForDPA(full_parameters,EleNum);
assert(norm(rr-R,'fro')==0 && norm(cc-C,'fro')/norm(C,'fro')<1e-12 && norm(ll-L,'fro')/norm(L,'fro')<1e-12);
Freq=[1e3;(1e4:1e4:2e6)'];
[y,~,~,Sensi]=SimulForDPA(R,C,L,G,Freq,A);
truth=full_parameters; truth(EleNum+4)=1.13*truth(EleNum+4);
[rt,ct,lt]=MatrGenForDPA(truth,EleNum);
[target,~,~,~]=SimulForDPA(rt,ct,lt,G,Freq,A);
DH=target-y; xxx=3;
[MDIf,MDIp,CritNum,ParaSensiMag,se,DH0,seOrig,DH0Orig]=MDIFreMulti(Sensi,DH,xxx);
MDIseDH0=seDH0(se,DH0,xxx);
NormSensiSum=sum(abs(Sensi.*(full_parameters.')./y),1).';
[~,~,~,~,~,~,SynthPara]=ParaSecDete(MDIseDH0,NormSensiSum,xxx);
[~,chosen]=max(MDIseDH0(EleNum+1:2*EleNum,1));
chosen=chosen+EleNum;
seri=[real(se{1});imag(se{1})]; DHri=[real(DH0{1});imag(DH0{1})];
Dd=LocalParaManual(seri,DHri,chosen,EleNum);
task_out=tempname; mkdir(task_out);
save(fullfile(task_out,'native.mat'),'A','C','L','R','initial','full_parameters','Freq','y','Sensi','target','DH',...
    'MDIf','MDIp','CritNum','se','DH0','MDIseDH0','NormSensiSum','SynthPara','chosen','Dd',...
    'selected_source','candidate_minima','-v7');
fprintf('EXP053_NATIVE_DIRECTORY=%s\n',task_out);
fprintf('EXP053_SELECTED_SOURCE=%s\n',selected_source);
fprintf('EXP053_L_MIN=%g\n',min(eig(L)));
