import numpy as np
import torch.nn as nn

class SpatialAttentionHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.A=np.tile(np.eye(2)*2,(64,1,1))
        self.r=np.zeros((64,2))
    def forward(self,frame):
        x=frame.reshape(-1,8)
        v=x[:,0]>0
        if not v.any(): return np.zeros((8,8))
        r,g,b=-np.log(x[v,:3]/x[v,3:6]).T
        y=(g-(r+b)/2)/x[v,6]
        u=np.array([(r+b)*20,(r-b)*25]).T
        noise=x[v,7]
        leak=np.einsum('ij,ij->i',u,np.linalg.solve(self.A[v],self.r[v,:,None])[...,0])
        residual=y-leak
        w=1/(.025+noise**2)
        z=np.median(residual)
        for _ in range(3):
            z=np.average(residual,weights=w/np.hypot(1,(residual-z)/(.2+noise)))
        self.A[v]=.995*self.A[v]+u[:,:,None]*u[:,None,:]
        self.r[v]=.995*self.r[v]+u*(y-z)[:,None]
        # Prefer clean cells, with extra leverage to balance signed leakage
        prior=w/(1+(leak/.27)**2)/(1+((residual-z)/(.36+noise))**2)
        tilt=np.clip(-np.average(leak,weights=prior)/(.03+np.average(leak**2,weights=prior)),-4,4)
        prior*=np.exp(np.clip(tilt*leak,-2,2))
        p=prior/prior.sum()
        while p.max()>.159:
            p=np.minimum(p,.155)
            p/=p.sum()
        logits=np.zeros(64)
        logits[v]=np.log(np.maximum(p,1e-15))
        return logits.reshape(8,8)
