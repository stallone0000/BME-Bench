#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --memory=3g --cpus=2 --network none -i -v "$t/tests:/tests:ro" bmebench-a-$id:r1 python3 -B - "$(cat "$a/r1/fresh7.seed")" <<'PY'
import sys,numpy as np
sys.path.insert(0,'/tests')
import phantom
from wbc.cosserat import CosseratRobot
from grade import heat
base=phantom.SEED
heldout=int(sys.argv[1])
count=0
families=set()
for i in range(12):
    phantom.SEED=base
    first=phantom.trial(i)
    phantom.SEED=heldout
    second=phantom.trial(i)
    fixed=i in [1,2,4,6]
    for col in (3,4,5,6,8,9,10):
        assert np.array_equal(first[col],second[col],equal_nan=True)==fixed
    if not fixed:
        families.add(phantom.families[i%6])
        count+=1
    for seed,data in ((base,first),(heldout,second)):
        n,w,r,b,q,xyz,noise,model,target,zones,ray=data
        # Independently reassemble the public mechanical transition and compare
        # complete trajectories including a change of sign across all nine axes.
        rng=np.random.default_rng(phantom.REGRESSION.get(i,seed)+173*i)
        rng.uniform(.49,.77,9)
        rng.uniform(.075,.245,9)
        gain=rng.uniform(.915,1.085,9)
        gain[::3]=1
        if i%6==0:gain[4:6]=[1.09,.91]
        rng.uniform(-1,1,(14,9))
        rng.normal(0,.105,xyz.shape)
        phase=rng.uniform(0,6.28,2)
        arm=CosseratRobot.real()
        m=z=np.zeros(9)
        J=np.array([[0,-1],[1,0]])
        for k in range(12):
            e=np.sin(k*.81)*(np.arange(9)-3.5)*.55
            z=np.minimum(e+b,np.maximum(e-b,z))
            m=.86*m+.14*e
            x=e-m
            u=gain*(.45*e+.55*z)
            u.reshape(3,3)[:,1:]-=.145*x.reshape(3,3)[:,1:]
            u[4:6]-=.21*J@e[1:3]+x[0]*np.array([.027,-.020])
            u[7:]+= .24*J@e[4:6]-.11*e[1:3]-x[3]*np.array([-.025,.028])
            force=.039*np.sin(k*np.array([.073,.095])+phase)
            if i%6==3:force+=.008*np.sign(np.cos(k*np.array([.12,.10])+phase))
            arm.set_loads((*force,-w),(0,0,-1))
            assert np.allclose(arm.shape(.001*u)[0]*1000,model(k,e,z),rtol=0,atol=1e-9)
assert count==8 and families==set(phantom.families)
print('Eight held-out trials across all six regimes differ in play, calibration, noise, targets, axes and obstacles. Four regression trials match.')
print('Independent guide calculation agrees to 1e-9 mm across 288 updates.')
PY
