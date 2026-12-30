from pathlib import Path
import numpy as np
from phantom import heart, Simulator, REGIMES, COUNT
from integral_transform import project
from predict import Field

ctx = {}
exec(Path('/frozen/verify.py').read_text().split('def execute():')[0],ctx)
grade = ctx['grade']
np.seterr(over='raise',invalid='raise')
shortfall = 0
situations = np.zeros(2,int)
total = feasible = valid = rejects = 0
for n in range(4*COUNT):
    c,truth = heart(list(REGIMES)[n//COUNT],176150+n,project)
    f,d,y,B,g,a,skew,response,(T,U,P) = truth
    assert 500<=len(T)<=2000 and 4000<=len(B)<=20000
    assert np.isfinite(P[:,0]).all()
    assert np.allclose(c['fractions'].sum(axis=1),1)
    assert np.allclose(np.trace(c['moment'],axis1=1,axis2=2),1)
    assert np.allclose(skew.sum(1),0)
    assert (c['cycle']>=230).all() and (c['cycle']<=400).all()
    wall = Field(c,B)
    q,r,m = wall.plan(f,d**-.5,g)
    np.testing.assert_allclose(q,np.vstack([T,U[np.arange(len(m)),m]]),atol=1e-9,rtol=0)
    np.testing.assert_allclose(r,P.min(1),atol=1e-9,rtol=0)
    choice = c['leads'][r.argmin()]
    out = dict(focus=np.array(f),lead=choice,d=d,maps=q,program=m,offset=a,skew=skew,coeff=B,picks=y,recovery=g)
    def evaluate(**changes):
        try:
            return grade(c,truth,dict(out,**changes))[0]
        except ValueError as e:
            return [str(e)]
    assert not evaluate()
    valid += 1
    wrong = m.copy()
    blocked = np.argwhere(~np.isfinite(P))
    if len(blocked):
        j,k = blocked[0]
        wrong[j] = k
        assert 'energy' in evaluate(program=wrong)
        rejects += 1
    for fault in [dict(program=m+.1),dict(skew=skew+1.),dict(recovery=g*0),
                  dict(maps=q+.2),dict(coeff=B+.01),dict(offset=a+np.nan),
                  dict(lead=np.array(-1)),dict(picks=y*0),dict(d=d*0)]:
        assert evaluate(**fault)
        rejects += 1
    # Compare every feasible schedule against one- and two-beat truncations.
    sim = Simulator(c,B,d,g)
    partial = np.full((2,*P.shape),np.inf)
    for j,k in np.argwhere(np.isfinite(P)):
        state,t = np.zeros_like(T),T
        peaks = []
        for i in range(2):
            dt = c['cycle'][i]
            delay = c['delay'][j]*(1-.8*c['modes'][k,i])
            state,t = sim.step(t,state,dt,f,c['leads'][j],delay)
            peaks.append(t.max())
            partial[i,j,k] = .6*np.mean(peaks)+.4*max(peaks)
    for i in range(2):
        best = partial[i].min(1)
        # Even granting the best suffix for any tied truncated optimum.
        optimistic = np.min(np.where(partial[i]<=best[:,None]+1e-5,P,np.inf),axis=1)
        situations[i] += np.count_nonzero(optimistic>P.min(1)+1e-5)
    cap,start,rate = c['budget']
    nominal = c['cost'][:,None]*(1+1.5*c['modes']).sum(1)
    shortfall += np.sum((nominal<=start+rate*c['cycle'].sum())&~np.isfinite(P))
    total += P.size
    feasible += np.isfinite(P).sum()
print('clean',valid,'mutants rejected',rejects,'pairs',total,'feasible',feasible,'total-only unsafe',shortfall)
print('leads where no truncated optimum is optimal at five beats',situations)
assert min(situations)>0 and shortfall>0
