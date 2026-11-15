import json,time
import numpy as np
import mph
from inspect_model import ROOT,OUT,SOURCE
from verify_teachers import geometry,skin_mesh,set_excitation,g,difference

client=mph.start(cores=4,version='6.4'); model=client.load(SOURCE)
binding=geometry(model,domain_scale=16,outer_ground=False);skin_mesh(model,binding,2.5)
model.java.study('stdC2').feature('step1').set('activate',['es','on','inductioncurrents','off'])
c=np.zeros((8,8));ds=g.dataset(model,'dset1')
for k in range(8):
    set_excitation(model,'V',np.eye(8)[k]);model.java.study('stdC2').run()
    for i in range(8):c[i,k]=g.scalar(model,f'es.Q0_{i+1}',ds)
    print('Dense domain16 C',k+1,flush=True)
old=np.loadtxt(OUT/'open_baseline_ultra_C/C.csv',delimiter=',',skiprows=1,usecols=range(1,9))
folder=OUT/'open_baseline_dense_domain16';folder.mkdir(exist_ok=True);g.write_matrix(folder/'C.csv',c)
result=difference(old,c);(folder/'metadata.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
model.save(ROOT/'models/open_baseline_dense_domain16.mph');print('DENSE DOMAIN CHECK',json.dumps(result),flush=True)
