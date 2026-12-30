"""Separate motion planner using only the third-party interpolator."""
import numpy as np
import ruckig


def plan(c):
    selected=[]
    a=[]
    delay=[]
    for w in c['windows']:
        def merit(j):
            start,r=w[j]
            risk=c['obstruction'][:,start:start+len(r)]
            return np.mean(risk**2)+.01*abs(len(r)-9)
        j=min(range(len(w)),key=merit)
        selected.append(j)
        b,r=w[j]
        if a: delay.append(c['up'])
        a+=list(range(b,b+len(r)))
        delay.extend([c['down']]*(len(r)-1))
    irr=.005*c['mu'][a]+.002*(c['spots'][a]-1)
    m=c['machine']
    v=np.linspace(0,m['v_max'],c['levels'])
    otg=ruckig.Ruckig(1)
    u=ruckig.InputParameter(1)
    u.min_velocity=[-1e-16]
    u.max_velocity=[m['v_max']]
    u.max_acceleration=[m['a_max']]
    u.min_acceleration=[m['a_min']]
    u.max_jerk=[m['j_max']]
    frontier={0:(0.,[0])}
    for i,gap in enumerate(np.diff(a)*c['pitch']):
        u.minimum_duration=delay[i]
        nxt={}
        for j,x in enumerate(v):
            if x*irr[i+1]>c['window']: continue
            for k,(cost,path) in frontier.items():
                u.current_velocity=[v[k]]
                u.target_velocity=[x]
                u.target_position=[gap-.5*(v[k]*irr[i]+x*irr[i+1])]
                t=ruckig.Trajectory(1)
                try:
                    if otg.calculate(u,t)!=ruckig.Result.Working: continue
                except ruckig.RuckigError: continue
                cand=cost+t.duration
                if j not in nxt or cand<nxt[j][0]:
                    nxt[j]=(cand,path+[j])
        frontier=nxt
    return dict(choice=selected,trim=[0]*len(a),speed=frontier[0][1])
