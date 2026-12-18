"""Shared voltage design and nonnegative fit; input in V, mA, branch pF and inverse mH."""
import numpy as np
cases={140:['T11','T09','O08','T02','T07'],160:['T12','T10','O09','T03','T08']}
ports=['Palpha','Pbeta','Salpha','Sbeta']
H=np.arange(2,41)
bands={'all':H>=2,'low':H<22,'high':H>=22}
names='C12 C13 C14 C23 C24 C34 Gp Gs Gleak'.split()
edges=np.array([a-b for i,a in enumerate(np.eye(4)) for b in np.eye(4)[i+1:]])
U=np.array([edges[0],edges[5],edges[0]-edges[5]])
def norm(x):return np.sqrt(2)*np.linalg.norm(x)
def stack(x):return np.concatenate([x.real,x.imag],axis=0)
def design(data,angle,sign):
    v,i=data[:,H,:]
    r=np.exp(1j*H*np.deg2rad(angle))
    dp=v[:,:2].mean(1)
    ds=v[:,2:].mean(1)*r
    W=np.stack([dp,-dp,ds,-ds],axis=1)/2 # assumed AC c=0, not measured
    y=i*sign
    y[:,2:]*=r[:,None]
    s=2j*np.pi*50000*H[:,None,None]
    AC=(W@edges.T)[:,None,:]*edges.T*1e-9*s
    AL=(W@U.T)[:,None,:]*U.T*1e6/s
    return np.concatenate([AC,AL],axis=2),y

def nnls(A,y):
    # Active-set NNLS; verify the optima by primal/dual KKT conditions.
    scale=np.linalg.norm(A,axis=0)
    B=A/scale
    x=np.zeros(len(scale))
    active=np.zeros(len(x),dtype=bool)
    for _ in range(80):
        grad=B.T@(y-B@x)
        grad[active]=-np.inf
        if max(grad)<1e-10:break
        active[grad.argmax()]=True
        for _ in range(80):
            z=np.zeros_like(x)
            z[active]=np.linalg.lstsq(B[:,active],y,rcond=None)[0]
            bad=(z<=0)&active
            if not bad.any():
                x=z
                break
            x+=np.min(x[bad]/(x[bad]-z[bad]))*(z-x)
            active[x<=1e-11]=False
            x[~active]=0
    g=B.T@(y-B@x)
    err=max(0.,g.max(),abs(g[active]).max(initial=0),-x.min())
    assert err<1e-7,err
    return x/scale,err
