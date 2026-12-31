import sys
sys.path[:0] = ['/workspace','/tests']
from phantom import network
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import euclidean
import audit
import numpy as np
x,y,_,_ = network(12345671, 4, wards=6, days=1)
stats = audit.calibrate(x[0])
p = np.vstack((np.eye(7),np.random.default_rng(28).dirichlet(np.ones(7), 6)))
a = audit.performance(p, audit.ranks(x,y))
d = audit.drift(p,x[:,:128],stats)
assert np.isfinite(a).all() and np.isfinite(d).all()
for i,w in enumerate(p):
    weights = np.repeat(w, x.shape[1])
    for j in range(3):
        score = roc_auc_score(y[:,:,j].ravel(), x[:,:,9+j].ravel(), sample_weight=weights)
        assert abs(score-a[i,j]) < 1e-10
    weights = np.repeat(w,128)
    ds=[]
    for j in range(12):
        z = x[:,:128,j]
        if j<2:
            a0 = np.bincount(z[0].astype(int), minlength=3)/128
            a1 = np.bincount(z.ravel().astype(int), weights=weights, minlength=3)/128
            ds.append(euclidean(np.sqrt(a0),np.sqrt(a1))/np.sqrt(2))
        else:
            ds.append(wasserstein_distance(z[0],z.ravel(),v_weights=weights))
    standardized=(np.array(ds)-stats.values[0])/stats.values[1]
    target=(standardized[:4].mean()+standardized[4:9].mean()+standardized[9:].mean())/3
    assert abs(target-d[i])<1e-10
print('13 audit panels agreed within 1e-10')
