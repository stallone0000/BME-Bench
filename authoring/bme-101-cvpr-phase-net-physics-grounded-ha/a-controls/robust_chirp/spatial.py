import numpy as np
from torch import nn

class SpatialAttentionHead(nn.Module):
    """IRLS consensus with color, broadband exposure and disparity history."""
    def __init__(self,in_channels):
        super().__init__()
        self.energy = np.ones((8,8))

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
