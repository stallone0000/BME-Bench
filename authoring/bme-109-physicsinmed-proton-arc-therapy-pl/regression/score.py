import math
import numpy as np
import motion

def require(ok, why):
    if not ok:
        raise ValueError(why)

def evaluate(c, plan):
    require(type(plan) is dict and set(plan)=={'choice','speed','trim'},'keys')
    for seq in plan.values():
        require(type(seq) is list and all(type(x) is int for x in seq),'integer lists')
    picks,trim,speed=(plan[key] for key in ('choice','trim','speed'))
    s=len(c['windows'])
    require(len(picks)==s,'sector count')
    angles,ranges,switch=[],[],[]
    for options,pick in zip(c['windows'],picks):
        require(0<=pick<len(options),'choice')
        start,nominal=options[pick]
        for j,r in enumerate(nominal):
            k=len(angles)
            require(k<len(trim) and abs(trim[k])<=4,'trim')
            value=int(r)+trim[k]
            require(value>0,'range')
            if j:
                require(abs(trim[k]-trim[k-1])<=1 and value<ranges[-1],'slew or descent')
            elif k:
                require(value>ranges[-1],'reset')
            if k:
                switch.append(c['down'] if j else c['up'])
            ranges.append(value)
            angles.append(start+j)
    require(len(trim)==len(speed)==len(angles),'length')
    require(speed[0]==speed[-1]==0 and all(0<=v<c['levels'] for v in speed),'speed')
    durations=.005*c['mu']+.002*(c['spots']-1)
    irr=durations[angles].tolist()
    gaps=[(b-a)*c['pitch'] for a,b in zip(angles,angles[1:])]
    machine=c['machine']
    grid=motion.linspace(0,machine['v_max'],c['levels'])
    t=0.
    cov=np.zeros_like(c['wet'][:,0,0])
    burden=np.zeros_like(cov)
    for k,(a,r) in enumerate(zip(angles,ranges)):
        if k:
            dt=motion.calc_time_between_segments(irr,switch,gaps,c['window'],k,
                    grid[speed[k-1]],grid[speed[k]],machine)
            require(math.isfinite(dt) and dt-irr[k-1]>=switch[k-1]-1e-7,'transition')
            t+=dt
        p=math.floor(8*((t+irr[k]/2)/c['period']+c['phase0']))%8
        w=c['wet'][:,p,a]
        q=c['obstruction'][p,a]
        hit=(r-c['band']<w)&(w<r)
        cov+=hit*(1-q)
        burden+=hit*q**2
    t+=irr[-1]
    best,_=motion.fastest(irr,switch,gaps,c['window'],machine,c['levels'])
    require(abs(t-best)<=1e-6,'suboptimal time')
    base=(s-1)*c['up']+s*(7*float(durations.min())+6*c['down'])
    losses=np.array([np.mean(np.maximum(0,c['goal']-1-cov)**2),
                     np.mean(np.maximum(0,cov-c['goal']-1)**2),burden.mean(),t-base])
    return dict(losses=losses.tolist(),ratios=(losses/c['limits']).tolist(),
                minimum=float(cov.min()),seconds=t)
