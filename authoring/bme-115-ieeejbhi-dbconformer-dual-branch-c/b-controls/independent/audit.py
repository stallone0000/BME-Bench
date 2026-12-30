import numpy as np
from phantom import *
stats=[]
for i in range(12):
    for j,(pkt,x,g) in enumerate(session(i)):
        m = pkt['modes']
        s = pkt['sigma']/rms(x)
        v = pkt['valid']
        assert np.max(abs(m.T@m-np.eye(8)))<1e-12 and abs(x-m@m.T@x).max()<1e-10
        assert np.max(abs(np.fft.rfft(x)[:,np.r_[0:16,161:513]]))<1e-9
        assert 3.85<=rms(x)<=4.15
        assert ((s>=.015)&(s<=.0165)).sum()==12 and ((s>=.12)&(s<=.135)).sum()==8
        assert not pkt['y'][~v].any() and .18<=1-v.mean()<=.26
        assert bool(pkt['pilot'].any())==(j in (0,2+i%3))
        assert .45<=g.min()<=g.max()<=1.6
        assert abs(g@np.linalg.pinv(B)@B-g).max()<1e-10
        if not pkt['pilot'].any():
            assert abs(g[:,0]-prior).max()<1e-10
        prior = (g@np.linalg.pinv(B))[:,-1]
        stats.append([rms(x),1-v.mean(),g.min(),g.max()])
print(len(stats),np.min(stats,0),np.max(stats,0))
