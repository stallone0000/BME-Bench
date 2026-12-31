import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from form_ed_ed_patches import ECGHeartBeatRepresentation


def scale(x,n):
    center = np.median(x[:n],0)
    spread = np.quantile(abs(x[:n]-center),.55,axis=0)+1.e-5
    return np.clip((x-center)/spread,-4,4)/np.sqrt(x.shape[1])


def estimate(x, codes, reg, length):
    n = len(codes)
    d = cdist(x,x[:n],'sqeuclidean')/length**2
    k = np.exp(-.5*d) + .35*x@x[:n].T
    weights = solve(k[:n]+reg*np.eye(n),codes-codes.mean(0),assume_a='pos')
    return k[n:]@weights+codes.mean(0)


def restore(x,n):
    # Predict missing leads by conditional expectation under a low-rank
    # model of the calibration cohort.
    center = np.nanmedian(x[:n],0)
    std = np.nanstd(x[:n],0)+1e-5
    u = ((x-center)/std).clip(-3.5,3.5)
    a = np.nan_to_num(u)
    for _ in range(3):
        cov = np.cov(a[:n].T)+.025*np.eye(a.shape[1])
        precision = np.linalg.inv(cov)
        fill = a - (a@precision)/precision.diagonal()
        a = np.where(np.isnan(u),fill,u)
    return scale(a,n)


def decode(x, ed, delta):
    # Factor out size. Extract timing and a spatial contraction profile
    # from low-order moments before estimating the full nonlinear cycle.
    n = len(ed)
    f = delta.reshape(n,13,-1)/ed[:,None]
    mass = f.sum(1)
    center = np.einsum("nts,t->ns",f,np.arange(13))/np.maximum(mass,1.e-8)
    peak = f.max(1)
    code = np.column_stack((mass,center,peak))
    pred = estimate(x,code,.17,4.)
    z = np.vstack((code,pred))
    z = (z-code.mean(0))/np.maximum(code.std(0),1.e-10)
    # Project the noisy estimated modes onto the calibration manifold.
    _,_,basis = np.linalg.svd(z[:n], full_matrices=False)
    z = z@basis[:4].T
    z = z/np.maximum(z[:n].std(0),1.e-10)/2
    return estimate(z, f.reshape(n,-1),.0002,2.4).reshape(-1,13,8)


class EmbeddingsReduction(nn.Module):
    def __init__(self):
        super().__init__()
        self.heartbeat_representation = ECGHeartBeatRepresentation()

    def _transform_mri_embeddings(self, hidden_state):
        batch_size = hidden_state.shape[0]
        all_tokens = hidden_state.reshape(batch_size, 13, 8, 8)
        all_tokens = all_tokens.mean(dim=2)
        return all_tokens

    def _transform_ecg_embeddings(self, hidden_state, rr):
        return self.heartbeat_representation(hidden_state, rr)

    def forward(self, beats, rr, cine):
        local = self._transform_ecg_embeddings(beats, rr)
        target = self._transform_mri_embeddings(cine)
        return self.project(local, target)

    def project(self, local, target):
        target = target.double().numpy()
        n = len(target)
        w,t,v,broad = local
        shape = scale(w[:,np.r_[2:14,48:79]],n)
        time = scale(t,n)
        amp = np.column_stack((restore(v,n),.1*restore(broad,n)))
        # Separate the much larger static size component from motion.
        ed = target[:,0]
        delta = (ed[:,None]-target).reshape(n,-1)
        x = np.column_stack((shape,time*.34,amp*.12))
        size = estimate(x,ed,.08,2.8)
        x = np.column_stack((shape*.36,time*.64,amp))
        motion = .5*estimate(x,delta,.028,2.8)+.5*estimate(x,delta,.058,3.4)
        shape_motion = decode(x,ed,delta)*size[:,None]
        out = size[:,None]-(.24*motion.reshape(-1,13,8)+.76*shape_motion).clip(0,16)
        return torch.from_numpy(out.clip(5,39))
