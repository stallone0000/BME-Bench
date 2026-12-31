"""Verify actual contact geometry, without simulating a new motion law."""
import numpy as np
import workloads as w
original=w._drive
def column(j):
    def unit(*args):
        signal=original(*args)
        return np.full_like(signal, float(args[-2]==j))
    return unit
def cosine(a,b):
    return np.clip((a*b).sum(-1),-1.,1.)
def degrees(z):
    return np.degrees(np.arccos(z))
extrema=[]
for fs in (100,200):
    t=np.arange(21*fs)/fs
    for spec in w.REGIMES:
        for k in range(12):
            r=np.random.default_rng(442+k)
            u=w._unit_vec(r)
            e1,e2=w._orthonormal_frame(u)
            nominal=r.uniform(24,37)
            def make():
                return w._gen_vibration(np.random.default_rng(13+k),t,fs,u,e1,e2,5.15,6*t,k*.4,spec,nominal)
            w._drive=column(0)
            a=make()
            w._drive=column(1)
            b=make()
            for vec in a,b:
                assert np.max(abs(np.linalg.norm(vec,axis=-1)-1))<1e-12
            n=np.cross(a,b)
            n/=np.linalg.norm(n,axis=-1,keepdims=True)
            tilt=degrees(abs(cosine(n,u)))
            separation=degrees(cosine(a,b))
            assert separation.min()>=66 and separation.max()<=114
            assert abs(tilt-nominal).max()<=6
            w._drive=original
            error=abs(cosine(n,make())).max()
            assert error<1e-12
            extrema.append([tilt.min(),tilt.max(),separation.min(),separation.max(),error])
low=np.min(extrema,axis=0)
high=np.max(extrema,axis=0)
print(len(extrema),'mode pairs. Tilt range',low[0],high[1],'separation',low[2],high[3],'worst out-of-plane acceleration',high[4])
