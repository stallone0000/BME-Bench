import numpy as np
import torch
import cv2
from .utils.util import warp_feature_with_flow
from scipy.special import expit
from scipy.optimize import minimize


def repair(images,teacher,restored,features,flow):
    # Robust transported regression on latent maps with a ridge prior.
    base = .88*teacher+.12*restored
    data = torch.from_numpy(np.concatenate([base[:,None],features],1))
    delta = data[1:]-warp_feature_with_flow(data[:-1],flow)
    v = delta.numpy().transpose(1,0,2,3).reshape(13,-1)
    y,A = v[0],v[1:]
    inside = (abs(base[1:])<9).ravel()
    w = inside.astype('f')
    for _ in range(6):
        gram = (A*w)@A.T
        coeff = -np.linalg.solve(gram+np.eye(12)*180,(A*w)@y)
        w = inside/np.sqrt(1+((y+coeff@A)/.55)**2)
    # Multi-scale echo ridge registration in decoder space. Penalize
    # changes that worsen transported agreement.
    mask = np.abs(base)<11
    F = features.transpose(1,0,2,3)[:,mask].astype(float)
    signal = []
    for I in images:
        low = cv2.GaussianBlur(I,(0,0),4)
        signal.append((I-low)/(.12+low))
    contrast = np.clip(np.stack(signal)[mask],-.65,.8)
    c0 = base[mask]
    reg = gram*.012+10*np.eye(12)
    def fun(b):
        u = (c0+b@F)/s
        q = contrast*np.exp(-.5*u*u)/s
        d = b-coeff
        return d@reg@d-q.sum(), 2*reg@d+F@(q*u)/s
    b = coeff
    for s in (2.8,1.7,1.,.7):
        b = minimize(fun,b,method='L-BFGS-B',jac=True).x
    z = base+np.einsum("i,tihw->thw",b.astype('f'),features)
    # Bidirectional confidence-weighted consensus.
    Y,X = np.indices(z.shape[1:],dtype='f')
    acc,den = z.copy(),np.ones_like(z)
    for i,(u,v) in enumerate(flow):
        rx,ry = X,Y
        for _ in range(3):
            a,b = [cv2.remap(g,rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for g in (u,v)]
            rx,ry = X+a,Y+b
        for j,k,x,y in [(i,i+1,X-u,Y-v),(i+1,i,rx,ry)]:
            prev = cv2.remap(z[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            error = cv2.remap(images[j],x,y,cv2.INTER_LINEAR)-images[k]
            weight = np.exp(-2*np.abs(error))/(1+((prev-z[k])/1.6)**2)
            acc[k] += weight*prev
            den[k] += weight
    return expit(acc/den)
