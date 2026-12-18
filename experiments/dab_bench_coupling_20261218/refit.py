"""Refit the diagonal phase independently and compare all vs odd training.
Requires private input in the documented format, NumPy and pandas.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from core import design, stack, nnls, norm, H, cases, bands

spec=pd.read_csv(sys.argv[1])
def read_record(code):
    t=spec[spec.code==code].sort_values('h')
    assert np.array_equal(t.h,np.arange(41))
    return np.array([t.Vre+1j*t.Vim,t.Ire_mA+1j*t.Iim_mA])
def search(tr,cols,mask):
    def one(angle,sg):
        D,y=design(tr,angle,sg)
        A=stack(D[mask][:,:,cols].reshape(-1,len(cols)))
        b=stack(y[mask].ravel())
        x,check=nnls(A,b)
        err=np.linalg.norm(A@x-b)
        return err,angle,sg,x,check,np.linalg.matrix_rank(A)
    _,a,s,*_=min(one(u,sg) for sg in [-1,1] for u in range(-90,91))
    return min(one(u/100,s) for u in range(max(-9000,a*100-100),min(9000,a*100+100)+1))
rows=[]
for a,b in [(140,160),(160,140)]:
    tr=np.stack([read_record(c) for c in cases[a][:4]],axis=-1)
    frozen=[]
    for name,cols in [('A',list(range(9))),('diag',[0,5,6,7,8])]:
        for subset,mask in [('all',H>=2),('odd',H%2==1)]:
            _,angle,s,x,check,rank=search(tr,cols,mask)
            frozen.append((name,cols,subset,mask,angle,s,x,rank,check))
    te=np.stack([read_record(c) for c in cases[b][:4]],axis=-1)
    for name,cols,subset,mask,angle,s,x,rank,check in frozen:
        D,_=design(np.stack([te[0],np.zeros_like(te[0])]),angle,s)
        p=D[:,:,cols]@x
        _,y=design(te,angle,s)
        row=dict(train=a,target=b,model=name,subset=subset,n=int(mask.sum()),phase=angle,sign=s,rank=rank)
        for key,m in dict(**bands,even=H%2==0,odd=H%2==1).items():
            row[key+'_pct']=100*norm((p-y)[m])/norm(y[m])
            row[key+'_err_mA']=norm((p-y)[m])
        rows.append(row)
df=pd.DataFrame(rows)
df.to_csv('refit.csv',index=False,float_format='%.10g')
print(df.round(5).to_string(index=False))
