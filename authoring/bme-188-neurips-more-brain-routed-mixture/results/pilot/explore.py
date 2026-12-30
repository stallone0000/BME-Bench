import sys,time
sys.path[:0]=['/workspace','/tests']
from brain_moe_encoder import instrument
import numpy as np, phantom
m=instrument()
def rel(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)
def score(p,a,b):
    w,M,s,x,c=a
    W,K,S,X=b
    def diff(z):
        r=z.reshape(-1,8,8)
        return np.stack([np.diff(r,axis=1),np.diff(r,axis=2).transpose(0,2,1)])
    def predict(k,o,z):
        return np.vstack([phantom.clean(p,r,k,f,z)[r['keep']] for r,f in zip(p['runs'],o)])
    return np.array([rel(w,W),rel(x,X),rel(diff(x),diff(X)),rel(predict(M,s,x),predict(K,S,X)),rel(c,m.condition(X,p['context']))])
vals=[]
for i in range(int(sys.argv[1])):
    t=time.time()
    name,cal,p,truth=phantom.case(i,172919)
    out=m(cal,p)
    vals.append(score(p,out,truth))
    print(name, np.round(vals[-1],5), 'mismatch',np.sum(out[2]!=truth[2]), 's',round(time.time()-t,3),flush=True)
print(np.mean(vals,0),np.max(vals,0))
