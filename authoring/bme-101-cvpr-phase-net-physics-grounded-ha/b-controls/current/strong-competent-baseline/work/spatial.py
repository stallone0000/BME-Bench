import numpy as np
from torch import nn

class SpatialAttentionHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.P=np.tile(np.eye(2)*.25,(64,1,1))
        self.coef=np.tile([.48,0.],(64,1))
        self.i=0
        self.phase=2*np.pi*np.subtract(*np.indices((8,8))[::-1]).flatten()/7
        self.h=np.zeros(2)
        self.H=np.eye(2)*50
    def forward(self,x):
        x=x.reshape(64,8)
        j=x[:,0]>0
        a=self.phase[j]+2*np.pi*1.18*self.i/30
        self.i+=1
        if not j.any(): return np.zeros((8,8))
        R,G,B=-np.log(x[j,:3]/x[j,3:6]).T
        y=(G-.5*(R+B))/x[j,6]
        v=x[j,7]**2
        A=np.column_stack([(R+B)/.064,(R-B)/.038])
        M=np.column_stack([np.sin(a),np.cos(a)])
        leak=(self.coef[j]*A).sum(1)+M@np.linalg.solve(self.H,self.h)
        PA=(self.P[j]@A[:,:,None])[:,:,0]
        var=v+(A*PA).sum(1)
        z=np.average(y-leak,weights=1/var)
        err=y-leak-z
        self.coef[j]+=PA*(err/var)[:,None]
        self.P[j]-=PA[:,:,None]*PA[:,None,:]/var[:,None,None]
        self.H+=M.T@(M/var[:,None])
        self.h+=M.T@((y-z-(self.coef[j]*A).sum(1))/var)
        w=np.exp(-np.minimum(32,(leak/.044)**2))/var
        u=y-z
        for _ in range(5):
            w/=w.sum()
            w*=np.exp(np.clip(-u*(w@u)/(.0001+w@(u*u)),-2,2))
        w/=w.sum()
        while w.max()>.159:
            w=np.minimum(w,.15)
            w/=w.sum()
        answer=np.zeros(64)
        answer[j]=np.log(w.clip(1e-16))
        return answer.reshape(8,8)
