"""Measure paired output changes after suppressing one source at a time."""
import sys,json
sys.path[:0]=['/workspace','/tests']
import pipeline,frames,gait,sim_gait
import numpy as np
changes=[]
for r in sim_gait.REGIMES:
    trial=sim_gait.generate_trial(r,0)
    q,stamps,lab,forces=[trial[k] for k in ('q','stamps','lab','forces')]
    x=frames.world(trial['samples'],q)
    clock=frames.synchronize(x,stamps,lab,forces)
    def rms(d):
        return float(np.sqrt(np.mean(d*d)))
    row={}
    for name,args in [
        ('clock_motion',(np.zeros_like(x),stamps,lab,forces)),
        ('clock_lab',(x,stamps,np.roll(lab,10,axis=0),forces)),
        ('clock_forces',(x,stamps,lab,np.roll(forces,10,axis=0)))]:
        row[name]=rms(frames.synchronize(*args)-clock)
    t=np.arange(len(x))
    for i,ts in enumerate([t,*clock.T]):
        for col in x[:,i].T:
            ok=np.isfinite(col)
            col[:]=np.interp(t,ts[ok],col[ok])
    p=pipeline.predict(x)
    lp=pipeline.predict(lab)
    def estimate(v,pred,ref):
        return pred+gait.reconstruct(v,pred,lab,forces,ref)
    y=estimate(x,p,lp)
    for j,site in enumerate(['back','left','right']):
        u=x.copy()
        u[:,j]=np.roll(x[:,j],6,axis=0)
        row['total_'+site]=100*rms((estimate(u,p,lp)-y).sum(1))
    row['field_prior']=100*rms(estimate(x,np.roll(p,6,axis=0),lp)-y)
    row['lab_prior']=100*rms(estimate(x,p,np.roll(lp,6,axis=0))-y)
    changes.append(row)
print(json.dumps({k:np.mean([r[k] for r in changes]) for k in changes[0]},indent=2))
