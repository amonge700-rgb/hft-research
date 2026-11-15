from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'
PORT=np.array([0,4,5,9]); INNER=np.array([1,2,3,6,7,8])
A=np.zeros((10,8)); D=np.zeros((10,8)); END=np.zeros((10,8))
for off,col in [(0,0),(5,4)]:
    for k in range(4):
        A[off+k,col+k]=-1; A[off+k+1,col+k]=1
        D[off+k,col+k]=D[off+k+1,col+k]=.5; END[off+k,col+k]=1

def read(label,kind): return np.loadtxt(OUT/label/(kind+'.csv'),delimiter=',',skiprows=1,usecols=range(1,9))

def network(c,l,frequency,midpoint=True,z=None):
    mapping=D if midpoint else END; cc=mapping@c@mapping.T
    radius=np.r_[np.full(4,.01125),np.full(4,.01325)]
    resistance=np.diag(2*np.pi*radius/(5.8e7*.0005*.001))
    w=2j*np.pi*frequency
    if z is None: z=resistance+w*l
    yn=A@np.linalg.solve(z,A.T)+w*cc
    v=np.zeros(10,complex); v[PORT]=[0,1,0,0]
    v[INNER]=np.linalg.solve(yn[np.ix_(INNER,INNER)],-yn[np.ix_(INNER,PORT)]@v[PORT])
    return v[PORT],v,D.T@v,(yn@v)[PORT]

def main():
    c_label='open_baseline_dense2p5' if (OUT/'open_baseline_dense2p5/C.csv').exists() else 'open_baseline_ultra_C'
    c=read(c_label,'C'); l=read('open_baseline_fine','L')
    rng=np.random.default_rng(4502); checks=[]
    for _ in range(10):
        v=rng.normal(size=10); energy=.5*(D.T@v)@c@(D.T@v); new=.5*v@(D@c@D.T)@v
        assert abs(new-energy)/abs(energy)<1e-12
        checks.append(abs(.5*v@(END@c@END.T)@v-energy)/abs(energy))
    records=[]
    zz_path=OUT/'single_conductor_Z.npz'; zz=np.load(zz_path) if zz_path.exists() else None
    field_path=OUT/'rlc_verified_currents.json'
    if not field_path.exists(): field_path=OUT/'rlc_anchor.json'
    for row in json.loads(field_path.read_text()):
        frequency=row['frequency']; fields=row['values']; native=lambda key:complex(*fields[key])
        phi=np.array([native('mean'+tag+'(V)') for tag in ['P1','P2','P3','P4','S1','S2','S3','S4']])
        current=np.array([native('mef.ICoil_1'),native('mef.ICoil_2')])
        branch=None; full=None; displacement=None
        if 'planeP1(mef.Jphi)' in fields:
            branch=np.array([native('plane'+tag+'(mef.Jphi)') for tag in ['P1','P2','P3','P4','S1','S2','S3','S4']])
            full=np.array([-branch[0],current[0],-branch[4],current[1]])
            displacement=np.r_[np.diff(branch[:4]),current[0]-branch[3],np.diff(branch[4:]),current[1]-branch[7]]
        choices=[('end_node_constant_RL',False,None),('midpoint_constant_RL',True,None)]
        if zz is not None:
            index=list(zz['frequencies']).index(frequency); choices.append(('midpoint_field_Z',True,zz['Z'][index]))
        for name,mid,z in choices:
            _,v,mean,ip=network(c,l,frequency,mid,z)
            predicted=ip[[1,3]]
            entry=dict(frequency_Hz=frequency,method=name,
                current_relative_error=float(np.linalg.norm(predicted-current)/np.linalg.norm(current)),
                potential_relative_error=float(np.linalg.norm(mean-phi)/np.linalg.norm(phi)),
                primary_potential_relative_error=float(np.linalg.norm(mean[:4]-phi[:4])/np.linalg.norm(phi[:4])),
                secondary_potential_absolute_rms_V=float(np.sqrt(np.mean(abs(mean[4:]-phi[4:])**2))),
                predicted_end_currents=[[x.real,x.imag] for x in predicted],
                field_end_currents=[[x.real,x.imag] for x in current],
                endpoint_potential_legacy_discrepancy=float(np.linalg.norm(END.T@v-phi)/np.linalg.norm(phi)))
            if full is not None:
                mode=np.array([[.5,-.5,0,0],[0,0,.5,-.5],[1,1,0,0],[0,0,1,1]])
                fm=mode@full; pm=mode@ip
                entry['four_modal_relative_errors']=(abs(pm-fm)/np.maximum(abs(fm),1e-30)).tolist()
                entry['net_displacement_relative_error']=float(np.linalg.norm(2j*np.pi*frequency*c@mean-displacement)/np.linalg.norm(displacement))
                entry['field_charge_balance_error']=float(np.linalg.norm(2j*np.pi*frequency*c@phi-displacement)/np.linalg.norm(displacement))
                entry['maximum_transverse_ratio']=float(np.max(abs(displacement)/np.maximum(abs(branch),1e-30)))
                entry['field_modal_currents']=[[x.real,x.imag] for x in fm]
            records.append(entry)
    summary=dict(records=records,capacitance_source=c_label,midpoint_energy_identity=True,legacy_end_mapping_energy_error_median=float(np.median(checks)))
    (OUT/'rlc_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
