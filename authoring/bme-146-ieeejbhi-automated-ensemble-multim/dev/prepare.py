import sys
sys.path[:0]=['/workspace','/tests','/solution']
from phantom import suite
from calibration import *
from src.interpretability_vision import explain
import torch,time
torch.manual_seed(18)
start = time.monotonic()
features_all = []
for s,i,p,val,y,x,t,reg,mass,k in suite(88111,int(sys.argv[1]),int(sys.argv[2])):
    w = search_weights(val,y)
    prob = np.average(p.predict(x,t).numpy(),0,weights=w)
    attr = explain(p,w,x,t,reg)
    logits = (p(x,t)-p(x*0,t*0)).numpy()
    alpha = w[:4]+w[-1]*np.array([.5,.5,0,0])
    check = alpha@(logits@(np.array([-1,1,1,-1,1,-1])/3))
    assert np.max(abs(check-attr.sum(1)))<1e-9
    features_all.append(features(prob,attr,mass))
    if not i: print(s,time.monotonic()-start,w.round(3))
np.save('/runs/X.npy',features_all)
