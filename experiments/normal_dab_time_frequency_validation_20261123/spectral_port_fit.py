"""Direct raw-portspectra and finite-record impedance equations; no time regressor imports."""
import numpy as np

def fit(data,start,stop,L,R):
    # data: t, vp, vs, vps, ip, is; current references are the two chosen entering ports.
    assert start>0 and stop<=len(data)
    dt=float(data[1,0]-data[0,0]);record=data[start:stop];n=len(record)
    f=np.fft.fftfreq(n,dt);take=(f>=1e6)&(f<=20e6)
    assert np.count_nonzero(take)>=3
    voltage=np.fft.fft(record[:,1:4],axis=0)[take]
    current=np.fft.fft(record[:,4:6],axis=0)[take]
    delta=(1-np.exp(-2j*np.pi*f[take]*dt))/dt
    boundary=(record[-1,1:4]-data[start-1,1:4])/dt
    derivative=delta[:,None]*voltage+boundary
    aa=[];bb=[];yy=[]
    for k,z in enumerate(delta):
        impedance=R+z*L
        magnetic=np.linalg.solve(impedance,voltage[k,:2])
        state_difference=np.linalg.solve(impedance,L/dt)
        a=np.array([[derivative[k,0],0,derivative[k,2]],
                    [0,derivative[k,1],-derivative[k,2]]])*1e-12
        aa.append(a);bb.append(state_difference);yy.append(current[k]-magnetic)
    a=np.vstack(aa);b=np.vstack(bb);y=np.concatenate(yy)
    a=np.vstack([a.real,a.imag]);b=np.vstack([b.real,b.imag]);y=np.r_[y.real,y.imag]
    q=np.linalg.qr(b,mode='reduced')[0];ae=a-q@(q.T@a);ye=y-q@(q.T@y)
    norms=np.linalg.norm(ae,axis=0);assert np.all(norms>0)
    cap=np.linalg.lstsq(ae/norms,ye,rcond=1e-10)[0]/norms
    sv=np.linalg.svd(ae/norms,compute_uv=False)
    return cap,dict(rank=int(np.sum(sv/sv[0]>=1e-3)),condition=float(sv[0]/sv[-1]),
                    selected_positive_bins=int(np.sum(take)),time_points=n,
                    max_voltage_boundary_V_per_s=float(np.max(abs(boundary))))
