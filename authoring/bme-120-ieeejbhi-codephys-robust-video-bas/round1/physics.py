"""Check private forward and scoring implementations on both full sweeps."""
import numpy as np
import clips, score, sys
rng=np.random.default_rng(252)
for seed in map(int,sys.argv[1:]):
    field=0.
    count=0
    for k,b in np.ndindex(len(clips.names), clips.runs):
        trial=list(clips.cycle(seed,k,b))
        B,L,R=[x[2] for x in trial]
        ref=trial[0][0][1]
        assert np.all(B[ref]==0) and np.all(R[ref]==0) and np.all(L[ref]==0)
        assert np.all(B[~ref]>L[~ref]) and np.all(L[~ref]>0)
        assert np.all((R[~ref]>0)&(R[~ref]<12))
        for e,((rgb,r,s,lag,u,hold,blur),p,target,ac) in enumerate(trial):
            assert r.sum()==16 and np.array_equal(r,ref)
            assert abs(p.mean())<1e-12 and abs(p.std()-1)<1e-12
            assert lag[0]==hold[0]==0
            assert np.all((blur>=0)&(blur<=.1))
            assert np.isnan(rgb).sum()==np.isnan(rgb[:,0,0,0]).sum()*192
            assert np.nanmin(rgb)>0 and np.nanmax(rgb)<=1
            assert np.isin(u,[0.,1.]).all()
            if e==0: assert u.sum()==0
            if e==1: assert u[0]==0 and u[-1]==1 and np.all(np.diff(u)>=0)
            if e==2: assert u[0]==1 and u[-1]==0 and np.any(np.diff(u)>0)
            count+=1
        dummy=np.zeros(75,dtype=int)
        bank=rng.normal(size=(64,16))
        perfect=[(g,p,dummy,dummy) for _,p,g,_ in trial]
        values=score.errors(trial,perfect,bank)
        field=max(field,values[:,-1].max())
        assert values.max()<1e-12
        wrong=list(perfect)
        wrong[0]=(B*.9,*wrong[0][1:])
        residuals=score.errors(trial,wrong,bank)
        assert np.all(residuals[:,-1]>.01)
        wrong=list(perfect)
        wrong[2]=(R*.9,*wrong[2][1:])
        residuals=score.errors(trial,wrong,bank)
        assert np.all(residuals[:2,-1]<1e-12) and residuals[2,-1]>.1
    print(seed,count,'blocks and counterfactuals checked. Perfect replay max field RMS',field)
assert np.allclose(clips.lap.sum(0),0)
assert np.allclose(clips.lap,clips.lap.T)
