#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls/blind1
docker run --rm --network none --cpus 2 --memory 4g -i -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" bmebench-b-$id:verify bash -c 'sh /solution/solve.sh; PYTHONPATH=/tests python3 -' <<'PY'
from scans import *
import engine,sampling
from hashlib import sha256
train,truth=make(3)
X,K,P,B,bad=truth
print('shapes',train['y'].shape,P.shape,'power err',abs((abs(train['sens'])**2).sum(-1)-1).max(),'max offset',abs(P).max((0,1)))
print('corruption',bad.sum(),'peripheral entries',(train['shot']>0).sum()*8)
print('mask',[(train['shot'][e]>=0).sum() for e in range(4)])
print('amp',abs(X[0]).max(),'truth RMS rate',np.sqrt(np.mean((110*np.log(abs(X[0][abs(X[0])>.2])/abs(X[-1][abs(X[0])>.2])))**2)))
initial=sampling.Chemical.initial
for branch in [0,-1,1,-2,2]:
    def changed(self,x):
        initial(self,x)
        self.phase[1]+=branch*2*np.pi
    sampling.Chemical.initial=changed
    z,p=engine.reconstruct(train)
    print(branch,metrics(train,truth,z.astype('c8'),p).tolist(),flush=True)
PY
