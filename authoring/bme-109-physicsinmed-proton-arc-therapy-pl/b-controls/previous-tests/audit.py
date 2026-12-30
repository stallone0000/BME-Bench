"""Trusted replay of an independently submitted trajectory."""
from math import floor, isfinite
import numpy as np


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integers(seq, n, low, high):
    require(type(seq) is list and len(seq)==n, 'list length')
    require(all(type(x) is int and low<=x<=high for x in seq), 'integer range')


def replay(engine, c, out):
    require(type(out) is dict and set(out)=={'choice','trim','speed'}, 'plan schema')
    slots = c['windows']
    choice, trim, speed = (out[key] for key in ('choice','trim','speed'))
    integers(choice,len(slots),0,max(map(len,slots))-1)
    selected = [w[j] for w,j in zip(slots,choice)]
    n = sum(len(r) for _,r in selected)
    integers(trim,n,-4,4)
    integers(speed,n,0,c['levels']-1)
    require(speed[0]==speed[-1]==0,'rest')
    angles, ranges, switches = [], [], []
    for start,r in selected:
        k = len(angles)
        levels = r + np.array(trim[k:k+len(r)])
        require(np.all(np.diff(levels)<0) and levels.min()>0,'descending sweep')
        require(np.all(np.abs(np.diff(trim[k:k+len(r)]))<=1), "trim slew")
        if k:
            require(levels[0]>ranges[-1], 'reset')
            switches.append(c['up'])
        switches.extend([c['down']]*(len(r)-1))
        angles.extend(range(start,start+len(r)))
        ranges.extend(levels)
    irr = [float(.005*c['mu'][j]+.002*(c['spots'][j]-1)) for j in angles]
    gap = (np.diff(angles)*c['pitch']).tolist()
    m = c['machine']
    optimum,_ = engine.fastest(irr,switches,gap,c['window'],m,c['levels'])
    vel = engine.linspace(0,m['v_max'],c['levels'])
    C = np.zeros((len(c['wet']),c['wet'].shape[-1]))
    B = np.zeros_like(C)
    t = 0.
    for k,(a,r) in enumerate(zip(angles,ranges)):
        if k:
            edge = engine.calc_time_between_segments(irr,switches,gap,c['window'],k,
                                                      vel[speed[k-1]],vel[speed[k]],m)
            require(isfinite(edge) and edge>=irr[k-1]+switches[k-1]-1e-7,'motion')
            t += edge
        phase = floor(8*((t+irr[k]/2)/c['period']+c['phase0']))%8
        w = c['wet'][:,phase,a]
        q = c['obstruction'][phase,a]
        hit = (w>r-c['band']) & (w<r)
        C += hit*(1-q)
        B += hit*q*q
    total = t+irr[-1]
    require(abs(total-optimum)<=1e-6, 'delivery optimality')
    goal = c['goal']
    low = np.mean(np.maximum(0,goal-1-C)**2)
    hot = np.mean(np.maximum(0,C-goal-1)**2)
    overhead = total - ((len(slots)-1)*c['up']+
                 len(slots)*(7*np.min(.005*c['mu']+.002*(c['spots']-1))+6*c['down']))
    return np.array([low,hot,B.mean(),overhead]),float(C.min()),float(total)
