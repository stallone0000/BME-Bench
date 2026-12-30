import numpy as np
from bench import subject, PROFILES
from utils.plant import render
for seed in (218493,619043872,93102847):
    peak = 0.
    total = 0
    for i,profile in enumerate(PROFILES):
        for j in range(24):
            data, truth, u, phase = subject(np.random.default_rng([seed,i,j]),profile)
            c,d,w,a,b = truth
            assert (abs(c-data['center'])<=.4*data['width']).all()
            assert (abs(d)<=.5*data['width']).all()
            assert (abs(w-data['width'])<.2*data['width']).all()
            assert (abs(a)+abs(b)<=6000).all()
            assert ((w>=.035)&(w<=.50)).all()
            assert (abs(c)+abs(d)<=2.95).all()
            assert (np.diff(c)-abs(np.diff(d))>=.04).all()
            raw = data['y']
            for sign in (-1,1):
                assert (np.isfinite(raw[sign*data['u']>0]).sum(axis=0)>=3).all()
            for phi in (phase,data['phase']):
                assert (phi[:,100]==0).all()
                rate=np.diff(phi)*500*30/np.pi
                assert ((rate>=45)&(rate<=105)).all()
            h=render(truth,u,phase)
            peak=max(peak,float(np.max(abs(h))))
            assert peak<=5
            # Independent scalar-step voltage integrator and explicit limb derivation.
            delta=phase[:,:-1,None]-c-u[:,None,None]*d
            delta=np.arctan2(np.sin(delta),np.cos(delta))
            forcing=-(np.exp(-delta**2/(2*w*w))*delta)@(a+u[:,None,None]*b).transpose(0,2,1)
            z=np.zeros((4,300,8))
            for k in range(299):
                z[:,k+1]=z[:,k]+(forcing[:,k]-z[:,k])*.002
            I,II=z[:,:,0],z[:,:,1]
            fixed=np.stack((I,II,II-I,-.5*(I+II),I-.5*II,II-.5*I),1)
            np.testing.assert_allclose(h[:,:6],fixed,rtol=0,atol=1e-12)
            np.testing.assert_allclose(h[:,6:],z[:,:,2:].transpose(0,2,1),rtol=0,atol=1e-12)
            total+=1
    print(seed,total,peak)
