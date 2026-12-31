"""Supplementary clock, rank, polarity and fine-control checks."""
import sys
import numpy as np
from dataclasses import replace
sys.path.insert(0, '/workspace')
from pipeline import Session
import phantom_sim as sim
from run_verifier import (_empty_acc, _accumulate_wearer_metrics, _check_drive_and_servo,
                           _finalize_metrics, REGIME_LIMITS)
all_pass=True
for pools in [2,4]:
    acc=_empty_acc()
    for w,n in enumerate((300,425,800,1000)):
        rng=np.random.default_rng([43915207,pools,w])
        anatomy=sim.sample_anatomy(rng)
        settings=replace(sim.REGIMES[1],live_ticks=n)
        cal=sim.generate_calibration_targets(rng, (1000,480,600,300)[w])
        y=sim.generate_live_targets(rng,settings)
        # Replace fine holds with exact bin and low activation boundaries.
        for d in range(4):
            col=y[:,d]
            for val in np.unique(col):
                if .12<=val<=.24 and (col==val).sum()>10:
                    dst=.10 if val<.175 else .25
                    for j in np.where(col==val)[0]:
                        col[j]=dst
                        if j>0 and abs(col[j-1]-dst)>.11: col[j-1]=dst-.105
                        if j+1<n and abs(col[j+1]-dst)>.11: col[j+1]=dst-.105
        assert abs(np.diff(y,axis=0)).max()<=.11
        hz=(50,60)[w%2]
        a=sim.simulate_stream(rng,anatomy,cal,hz,None,w,pools)
        b=sim.simulate_stream(rng,anatomy,y,hz,settings,w,pools)
        s=Session(hz,a,cal)
        last=np.zeros(4)
        hist=[]
        poses=[]
        for f in b:
            u,p=s.step(f)
            ok,msg,last,pose=_check_drive_and_servo(u,p,last,hist)
            assert ok,msg
            poses.append(pose)
        _accumulate_wearer_metrics(acc,np.stack(poses),y)
        print('sources',pools,'length',n,'estimated dimensions',s.pipe.model.groups.sum(1),'maximum change',np.max(np.abs(np.diff(y,axis=0))))
    scores=_finalize_metrics(acc)
    print('scores',scores)
    all_pass &= all(scores[k]<=v for k,v in REGIME_LIMITS.items())
open('/logs/verifier/reward.txt','w').write(str(float(all_pass))+'\n')
