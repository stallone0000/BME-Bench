import sys, time
sys.path[:0]=['/workspace','/tests']
import inference as solver
from phantom import case, np
def errors(out,truth,c):
    b,v,u = truth
    B,V,U = out[-3:]
    def rel(x,y):
        return np.sqrt(np.sum((x-y)**2)/np.sum(y*y))
    m=v>20
    M=V>20
    leaves = ~np.isin(np.arange(len(c['tree'])),c['parent'])
    return [np.sqrt(np.mean((B-b)**2)),rel(V,v),rel(np.diff(V,axis=0),np.diff(v,axis=0)),rel(U[:,leaves],u[:,leaves]),np.count_nonzero(m!=M)/(m.sum()+M.sum())]
for j in range(int(sys.argv[1])):
    start=time.monotonic()
    c,truth=case(48,j,0)
    pred=solver.predict_sequence(c)
    print(j, np.round(errors(pred,truth,c),5),round(time.monotonic()-start,3),np.round(pred[0][-3:],3),flush=True)
