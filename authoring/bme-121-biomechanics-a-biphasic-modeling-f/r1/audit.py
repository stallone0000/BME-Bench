from pathlib import Path
import numpy as np
import bench as b
import fit
import json

b.bind('/aux/ref.so')
out=[]
for seed in [b.SEED,int(Path('/aux/fresh.seed').read_text())]:
    b.SEED=seed
    for i in range(8):
        case,x=b.specimen(i)
        assert case['regime']=={(True,False):'luminal_capture',(False,True):'outer_capture',
                (True,True):'rapid_fixation',(False,False):'slow_washout'}[tuple(x[8:10]>=.013)]
        assert len(case['pressure'])==15 and np.shape(case['readings'])==(15,5)
        assert np.shape(case['detector'])==(8,2)
        for key,n in [('protocol',16),('pulses',14)]:
            w=np.array(case[key])
            assert w.shape==(n,3) and np.all(w>=[1.5,18,0]) and np.all(w<=[22,60,1])
        base=b.cycle(case,x)
        fine=b.cycle(case,x,stride=2)
        error=b.errors(base,fine)
        # Check two complete histories against an independent state and field implementation.
        disagreement=np.maximum(b.errors(fit.trajectory(case,x),base),
                                b.errors(fit.trajectory(case,x,refine=2),fine))
        assert np.all(error>1e-12) and np.max(disagreement/error)<.0001
        # Set only the earlier inlet commands to zero and compare at the last zero-inlet hold.
        idx=max(i for i,row in enumerate(case["protocol"]) if row[2]==0)
        zero=b.cycle(case,x,steps=[[p,d,0] for p,d,g in case['protocol']])
        assert np.all(zero[2]==0) and np.all(np.diff(base[2][:,:2],axis=0)>=0)
        assert np.all(base[2][idx]>0)
        V=np.array(case['protocol'])[:,1]*base[1]
        remaining=(V*(np.array(case['protocol'])[:,2]-base[2][:,2])).cumsum()
        H=.12*np.pi*(case['b0']**2-case['a0']**2)
        mobile=remaining-H*base[2][:,:2].sum(axis=1)
        assert np.all(mobile>=-1e-10)
        out.append(dict(seed=seed,index=i,min_denominator=min(error),
                        max_disagreement_ratio=max(disagreement/error),
                        washout_flux_change=base[1][idx]/zero[1][idx]-1,
                        washout_occupancies=base[2][idx,:2].tolist()))
print(json.dumps(out,indent=2))
