import sys
sys.path[:0]=['/workspace','/tests']
import engine,numpy as np
from phantom import acquisition, score, unit, norm, render
records=[]
for i in range(36):
    raw,truth=acquisition(*divmod(i,3))
    state=engine.estimate(raw)
    init,final=engine.replay(raw,state)
    assert np.isfinite(score(raw,truth,init,final)).all()
    s,R,P=final
    V,F=raw['V'],raw['F']
    def normals(x):
        a,b,c=x[F].transpose(1,0,2)
        return unit(np.cross(b-a,c-a))
    def lengths(x):
        return norm(x[F]-x[np.roll(F,1,axis=1)])
    ratio=lengths(P)/lengths(V)
    idx=state[1:801].astype(int)
    w=state[801:1601]
    Y=engine.prepare(raw)['target']
    def center(x): return x-np.average(x,axis=0,weights=w)
    cond=np.linalg.cond((center(V[idx])*w[:,None]).T@center(Y))
    records.append([P[:,2].min(),ratio.min(),ratio.max(),(normals(P)*(normals(V)@R.T)).sum(1).min(),np.count_nonzero(render(P,F,raw['K'])[0]),len(np.unique(idx[w>0])),cond,w.sum(),abs(state[-22:]).max()])
print('Z, edge min/max, normal, pixels, support, condition, weight sum, coefficient max')
print(np.min(records,axis=0).tolist())
print(np.max(records,axis=0).tolist())
