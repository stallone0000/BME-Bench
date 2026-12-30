import numpy as np
from scipy.special import expit
from .geometry import Geometry


class Transport(Geometry):
    def fit_distance_function(self,data):
        counts = data['counts'][:,:,0]
        edge = data['edge'][:,0]
        spacing = np.diff(edge,axis=1)[:,:1]
        centers = np.column_stack((edge-spacing,edge[:,-1:])) + .5*spacing
        # Undo known barcode mixing, subtract the previous read, and
        # match the three centroid displacements to a static saturation curve.
        b = data['bleed'][:,None]
        other = np.arange(len(b))^1
        # Bin grids differ, so unmix frequencies before integrating.
        f = counts/counts.sum(-1,keepdims=True)
        unmixed = ((1-b[other,:,None])*f-b[:,:,None]*f[other])/(1-b-b[other])[:,:,None]
        mean = (unmixed@centers[:,:,None])[:,:,0]
        carry = data['carry']
        if int(data['epoch'])==0:
            self.previous = self.field_last = 0.
        self.previous = (mean-carry*self.previous)/(1-carry)
        shifts = self.previous-self.score.mean(1,keepdims=True)
        x,h = np.meshgrid(np.linspace(-3,3,61),np.linspace(.5,3,26))
        curves = expit(h.reshape(-1,1)*(np.log(data['dose'])-x.reshape(-1,1)))
        mixed = curves[:,::2] @ data['mix'].T
        amp = ((shifts @ mixed.T)/np.sum(mixed**2,axis=1)).clip(0,3)
        idx = ((shifts[:,None]-amp[:,:,None]*mixed)**2).sum(2).argmin(1)
        fit = amp[np.arange(len(idx)),idx,None]*curves[idx]
        self.field_last = np.maximum(self.field_last,fit)
        return np.broadcast_to(self.field_last[:,:,None],(*fit.shape,self.score.shape[1])).copy()
