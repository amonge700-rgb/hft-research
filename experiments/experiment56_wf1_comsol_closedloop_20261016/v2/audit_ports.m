function audit_ports()
root=fileparts(mfilename('fullpath'));cd(root);
load('closedloop_16us_ports.mat','tp','vp','vs','ip','is','epsF');
assert(numel(tp)==numel(ip)&&numel(tp)==numel(is));
fprintf('AUDIT n=%d t_end_us=%.9g eps_fF=%.9g\n',numel(tp),tp(end)*1e6,epsF*1e15);
for k=1:3
 if k==1,ix=tp>=0;label='all';end
 if k==2,ix=tp>=4e-6 & tp<8e-6;label='4to8us';end
 if k==3,ix=tp>=12e-6 & tp<=16e-6;label='12to16us';end
 fprintf('WINDOW %s n=%d\n',label,sum(ix));
 for z=1:4
  if z==1,x=vp(ix);name='vp';end
  if z==2,x=vs(ix);name='vs';end
  if z==3,x=ip(ix);name='ip';end
  if z==4,x=is(ix);name='is';end
  fprintf(' %s min=%.9g max=%.9g rms=%.9g median_abs=%.9g frac_gt50=%g\n', ...
    name,min(x),max(x),sqrt(mean(x.^2)),median(abs(x)),mean(abs(x)>50));
 end
end
end
