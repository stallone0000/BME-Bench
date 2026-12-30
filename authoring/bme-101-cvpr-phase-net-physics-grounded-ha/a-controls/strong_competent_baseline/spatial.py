import numpy as np
from torch import nn

class SpatialAttentionHead(nn.Module):
    """IRLS consensus with color, broadband exposure and disparity history."""
    def __init__(self,in_channels):
        super().__init__()
        self.energy = np.ones((8,8))
        self.cov = np.eye(2)*8
        self.rhs = np.array([4.,4.])

    def forward(self,frame):
        live = frame[...,0]>0
        if not live.any():
            return np.zeros_like(self.energy)
        r,g,b = -np.log(frame[...,:3].clip(1.e-9)/frame[...,3:6]).transpose(2,0,1)
        sigma = frame[...,7]
        obs = (g-.5*(r+b))/frame[...,6]
        lum = .5*(r+b)
        tint = .5*(r-b)
        change = ((lum-.4*np.median(lum[live]))/.014)**2 + ((tint-.4*np.median(tint[live]))/.004)**2
        center = np.median(obs[live])
        residual = (obs-center)/sigma
        self.energy = .86*self.energy+.14*np.where(live,np.minimum(residual**2,12),1)
        precision = live/(sigma**2*(1+change)*(1+self.energy))
        for i in range(3):
            weights = precision/(1+((obs-center)/(1.7*sigma))**2)
            center = np.sum(weights*obs)/np.sum(weights)
        # Independent absolute calibration. Adjust regional influence
        # when the robust location disagrees with the optical reference.
        X = np.stack([lum/.05,tint/.01],axis=2)*(.005/frame[...,6,None])
        Y = obs[live]
        U = X[live] - X[live].mean(axis=0)
        self.cov = .98*self.cov + U.T@U
        self.rhs = .98*self.rhs + U.T@(Y-Y.mean())
        clean = obs - X@np.linalg.solve(self.cov,self.rhs)
        target = np.sum(clean*precision)/precision.sum()
        weights /= weights.sum()
        for _ in range(3):
            avg = weights.ravel()@obs.ravel()
            var = np.sum(weights*(obs-avg)**2)
            weights *= np.exp(np.clip((obs-avg)*(target-avg)/(.025+var),-1.5,1.5))
            weights /= weights.sum()
        for i in range(12):
            if weights.max()<=.158:
                break
            weights = weights.clip(max=.145)
            weights /= weights.sum()
        if weights.max()>.16:
            weights = .13*weights/weights.max()
            weights += (1-weights.sum())*live/live.sum()
        return np.log(weights.clip(1e-14))
