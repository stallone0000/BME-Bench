import sys,time,numpy as np
sys.path[:0]=['/workspace','/tests']
from hidden_regimes import Experiment,REGIMES,gate
from models.model import Model
from models.engine import Section,inputs
from threadpoolctl import threadpool_limits
from scipy.spatial.distance import cdist
def score(ex,ps,f):
    r,b,c=ex.truth
    def mean(v):return np.linalg.norm(v,axis=1).mean()
    def near(y):return np.argsort(cdist(y,y),axis=1)[:,1:9]
    return [1-gate(r,ps[0],ex.data['focus']).mean(), mean(ps[3]-b),mean(ps[6]-c),mean(f-r),1-np.mean([len(set(i)&set(j))/8 for i,j in zip(near(f),near(r))])]
def run(ex):
    d=ex.data
    model=Model(d)
    aims=[];caps=[]
    def predict(t,state):
        if t in (7,4):caps.append(ex.capture(len(caps),aims))
        p=model(inputs(d,t,state,caps.copy()))
        if t in (8,5):aims.append(p.copy())
        return p
    ps,f=Section(d,predict).run()
    return score(ex,ps,f)
if __name__=='__main__':
 with threadpool_limits(1):
    t=time.time()
    for name in REGIMES:
        v=np.array([run(Experiment(int(sys.argv[1]),name,i)) for i in range(int(sys.argv[2]))])
        print(name,v.mean(0),v.max(0),time.time()-t,flush=True)
