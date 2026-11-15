function audit_wiring()
root=fileparts(mfilename('fullpath'));cd(root);load_system('DAB_PowerCircuit');
mdl='DAB_PowerCircuit';
names={'CurrentSensor1','WF1_Is_port','Vpinv','Vsinv','1stFullBridge','2ndFullBridge','WF1_COMSOL_L8','WF1_COMSOL_C10','Electrical Reference1'};
for j=1:numel(names)
 b=[mdl '/' names{j}];
 fprintf('\nBLOCK %s\n',names{j});
 ph=get_param(b,'PortHandles');
 f=fieldnames(ph);
 for z=1:numel(f)
  hh=ph.(f{z});
  for k=1:numel(hh)
   lin=get_param(hh(k),'Line');
   if lin==-1,continue;end
   src=get_param(lin,'SrcPortHandle'); dst=get_param(lin,'DstPortHandle');
   ports=[src;dst(:)];
   fprintf(' %s%d line=%g endpoints=',f{z},k,lin);
   for q=1:numel(ports)
    if ports(q)>0
     par=get_param(ports(q),'Parent');
     fprintf('%s,',par);
    end
   end
   fprintf('\n');
  end
 end
end
end
