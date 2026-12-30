import sys
sys.path.insert(0,'/hidden')
from scans import *
for group in GROUPS:
    for j in range(3):
        scan,truth=acquire(group,j)
        X,K,P,b,spikes=truth
        assert np.max(abs(np.sum(abs(scan['sens'])**2,axis=-1)-1))<5e-7
        assert np.all(scan['y'][scan['shot']==-1]==0)
        assert np.all(~spikes[scan['shot']<=0])
        assert (scan['shot']==0).sum()==81
        print(group+str(j),errors(scan,truth,X,P)[5],np.sum(spikes),np.mean(scan['shot']>=0))
