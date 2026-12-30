import numpy as np
import torch
import cv2
from scipy.optimize import minimize
from scipy.special import expit
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _temporal(teacher,features,flow):
    # Split the well-observed motion-dependent errors from nearly
    # persistent bias modes before fitting the latter to the capsule.
    batch = torch.from_numpy(np.concatenate([teacher[:,None],features],1))
    diff = batch[1:] - warp_feature_with_flow(batch[:-1],flow)
    d = diff.permute(1,0,2,3).flatten(1).numpy()
    w = (np.abs(teacher[1:])<10).ravel().astype('f')
    A = d[1:]
    values,V = np.linalg.eigh((A*w)@A.T)
    split = np.argmax(np.diff(np.log(np.maximum(1.,values))))+1
    persistent, transient = V[:,:split],V[:,split:]
    X = transient.T@A
    for _ in range(3):
        b = -np.linalg.solve((X*w)@X.T,(X*w)@d[0])
        res = d[0]+b@X
        w = (np.abs(teacher[1:])<10).ravel() / (1+res**2)
    return transient@b,persistent


def _capsule(images,rough,basis):
    # Remove slow gain variation while preserving the echo maximum.
    echo = []
    for img in images:
        low = cv2.GaussianBlur(img,(0,0),5.)
        echo.append((img-low)/(low+.09))
    take = np.abs(rough)<12
    r = rough[take].astype(float)
    B = basis[:,take].astype(float)
    signal = np.clip(np.stack(echo)[take],-.65,.9).astype(float)
    # The capsule is the inner echo. Reward a weaker parallel return
    # outside and penalize a competing interface on the gland side.
    def objective(w):
        z = r+w@B
        val,der = 0.,np.zeros_like(z)
        for center,width,amplitude in profile:
            d = (z-center)/width
            values = signal*np.exp(-.5*d*d)*(amplitude/width)
            val -= values.sum()
            der += values*d/width
        return val+strength*(w@w), B@der+2*strength*w
    def solve(w):
        return minimize(objective,w,jac=True,method="BFGS",options={"maxiter":15})
    intercept = np.linalg.lstsq(B[:,:2048].T,np.ones(2048),rcond=None)[0]
    profile = [(0,2.,1.),(-4.,2.,.52),(3.4,2.,-.55)]
    strength = 6.
    opt = min((solve(start*intercept) for start in [-2.,1.5]),key=lambda q:q.fun)
    w = opt.x
    for scale,strength in [(1.10,4.),(.67,3.)]:
        profile = [(0,scale,1.),(-4.5,1.4,.42),(3.8,1.5,-.22)]
        w = solve(w).x
    # Small contrast step biases the envelope peak outward.
    w -= .105*intercept
    return w.astype('f')


def repair(images,teacher,restored,features,flow):
    beta,basis = _temporal(teacher,features,flow)
    X = features.transpose(1,0,2,3).reshape(len(beta),-1)
    shape = teacher.shape
    rough = teacher+(beta@X).reshape(shape)
    B = (basis.T@X).reshape(-1,*shape)
    offset = _capsule(images,rough,B)
    z = rough+(offset@B.reshape(len(B),-1)).reshape(shape)
    # Compound echoes in material coordinates. Use both directions and
    # compose maps before sampling to avoid repeated interpolation blur.
    f = torch.from_numpy(flow)
    inv = -f.clone()
    for _ in range(4):
        inv = -warp_feature_with_flow(f,inv)
    t = torch.from_numpy(z[:,None])
    acc = t.clone()
    weight = torch.ones_like(t)
    for field,reverse in [(f,False),(inv.flip(0),True)]:
        source = t.flip(0) if reverse else t
        comp = field
        for lag in range(1,len(z)):
            if lag>1:
                comp = field[lag-1:]+warp_feature_with_flow(comp[:-1],field[lag-1:])
            history = warp_image_with_flow(source[:-lag],comp)
            wt = 1/(1+(history-source[lag:])**2/8+.02*lag)
            if reverse:
                acc[:-lag] += (wt*history).flip(0)
                weight[:-lag] += wt.flip(0)
            else:
                acc[lag:] += wt*history
                weight[lag:] += wt
    return expit((acc/weight)[:,0].numpy())
