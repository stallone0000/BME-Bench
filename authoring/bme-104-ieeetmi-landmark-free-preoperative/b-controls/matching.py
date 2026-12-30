import numpy as np
from torch import nn

class Matching(nn.Module):
    def forward(self,frame):
        sim = frame['dst']@frame['src'].T
        idx = sim.argmax(1)
        x,y = frame['V'][idx],frame['target']
        rng = np.random.default_rng(287)
        # Draw quartets with consistent pairwise lengths, then refine a robust similarity.
        sel = rng.integers(len(x),size=(4096,4))
        a,b = x[sel],y[sel]
        m,n = a.mean(1),b.mean(1)
        a,b = a-m[:,None],b-n[:,None]
        u,_,vt = np.linalg.svd(a.transpose(0,2,1)@b)
        u[:,:,2] *= np.linalg.det(u@vt)[:,None]
        Q = u@vt
        s = np.sqrt((a*a).sum((1,2))/((b*b).sum((1,2))+1e-9))
        t = n*s[:,None]-(m[:,None]@Q)[:,0]
        fit = ((a@Q-b*s[:,None,None])**2).sum((1,2))
        candidates = np.argsort(fit+1e6*((s<.6)|(s>1.6)))[:128]
        residual = x@Q[candidates]+t[candidates,None]-y*s[candidates,None,None]
        d = np.linalg.norm(residual,axis=2)
        err = d[np.argmin(np.minimum(d,12).sum(1))]
        for cutoff in [18,15,12,11,10,10,10,10]:
            w = np.maximum(0,1-(err/cutoff)**2)**2 * sim.max(1)**2
            m,n = np.average(x,0,w),np.average(y,0,w)
            a,b = x-m,y-n
            u,_,vt = np.linalg.svd((a.T*w)@b)
            u[:,2] *= np.linalg.det(u@vt)
            s = np.sqrt(w@(a*a).sum(1)/(w@(b*b).sum(1)))
            err = np.linalg.norm(a@u@vt-s*b,axis=1)
        return s,idx,w
