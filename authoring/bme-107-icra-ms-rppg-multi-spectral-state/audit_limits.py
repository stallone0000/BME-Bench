import sys
sys.path.extend(['/workspace','/tests'])
import numpy as np
import loader, reader, phantom
instance=reader.calibrated()
preds=[]
rates=[]
refs=[]
truth=[]
for i in range(12):
    for j in range(3):
        sample,q,f=phantom.record(i,j)
        p=loader.restore(sample)
        r=instance.rate(p,reader.response_of(instance,sample,p))
        preds.append(p)
        rates.append(r)
        refs.append(q)
        truth.append(f)
for name,a in [('pred',preds),('rate',rates),('q',refs),('truth',truth)]:
    print(name, np.shape(a),np.isfinite(a).all(), np.min(a),np.max(a),np.std(a,axis=1).min())
