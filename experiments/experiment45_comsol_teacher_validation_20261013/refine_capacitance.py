import json,time
import numpy as np
import mph
from inspect_model import ROOT,OUT,SOURCE
from verify_teachers import geometry,skin_mesh,set_excitation,g,difference

client=mph.start(cores=4,version='6.4'); model=client.load(SOURCE)
binding=geometry(model,domain_scale=8,outer_ground=False); elements=skin_mesh(model,binding,2.5)
model.java.study('stdC2').feature('step1').set('activate',['es','on','inductioncurrents','off'])
c=np.zeros((8,8)); ds=g.dataset(model,'dset1');tic=time.perf_counter()
for k in range(8):
    set_excitation(model,'V',np.eye(8)[k]);model.java.study('stdC2').run()
    for i in range(8):c[i,k]=g.scalar(model,f'es.Q0_{i+1}',ds)
    print('Ultra capacitance',k+1,'/8',flush=True)
old=np.loadtxt(OUT/'open_baseline_fine/C.csv',delimiter=',',skiprows=1,usecols=range(1,9))
folder=OUT/'open_baseline_ultra_C';folder.mkdir(exist_ok=True);g.write_matrix(folder/'C.csv',c)
comparison=difference(old,c)
(folder/'metadata.json').write_text(json.dumps(dict(elements=elements,comparison=comparison,seconds=time.perf_counter()-tic),indent=2),encoding='utf-8')
model.save(ROOT/'models/open_baseline_ultra_C.mph')
print('CAPACITANCE ULTRA COMPLETE',json.dumps(comparison),flush=True)
