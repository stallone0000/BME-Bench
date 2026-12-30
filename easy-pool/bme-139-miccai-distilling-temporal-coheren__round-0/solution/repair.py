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
    return transient@b,persistent,np.median(np.abs(res[w>0]))


def _radial(rough, basis):
    # A material ray has an angle-dependent intercept and a slope
    # identical on opposite rays. Fit the angular terms independently
    # per frame, allowing center shifts and axial curvature.
    y,x = np.indices(rough.shape[1:],dtype=float)
    rows = []
    for frame,modes in zip(rough[::2],basis.transpose(1,0,2,3)[::2]):
        cy,cx = np.unravel_index(frame.argmax(),frame.shape)
        dy,dx = np.gradient(frame.astype(float))
        for step in range(3):
            u,v = x-cx,y-cy
            radius = np.hypot(u,v)
            keep = (radius>6)&(radius<38)
            r = radius[keep]
            angle = np.arctan2(v[keep],u[keep])
            design = [np.ones_like(r), r]
            for k in range(1,13):
                for harmonic in (np.cos(k*angle),np.sin(k*angle)):
                    design.append(harmonic)
                    if k%2==0 and k<=6:
                        design.append(r*harmonic)
            design.extend([u[keep]**2*dy[keep],dx[keep],dy[keep]])
            D = np.stack(design,1)
            data = np.column_stack((frame[keep],modes[:,keep].T))
            fit = np.linalg.lstsq(D.T@D,D.T@data,rcond=1e-12)[0]
            cx -= fit[-2,0]
            cy -= fit[-1,0]
        rows.append(data-D@fit)
    residual = np.vstack(rows)
    return residual.T@residual


def _capsule(images,rough,basis,noise):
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
    # Only constrain the radial profile when adjacent transported
    # logits agree to subpixel accuracy after drift removal.
    gram = _radial(rough,basis) if noise < .18 else None
    def objective(w):
        z = r+w@B
        val,der = 0.,np.zeros_like(z)
        for center,width,amplitude in profile:
            d = (z-center)/width
            values = signal*np.exp(-.5*d*d)*(amplitude/width)
            val -= values.sum()
            der += values*d/width
        if gram is not None:
            v = np.r_[1.,w]
            g = penalty*gram@v
            val += v@g
            der2 = 2*g[1:]
        else:
            der2 = 0
        return val+strength*(w@w), B@der+der2+2*strength*w
    def solve(w):
        return minimize(objective,w,jac=True,method="BFGS",options={"maxiter":15})
    intercept = np.linalg.lstsq(B[:,:2048].T,np.ones(min(2048,B.shape[1])),rcond=None)[0]
    profile = [(0,2.,1.),(-4.,2.,.52),(3.4,2.,-.55)]
    strength = 6.
    penalty = 0.
    opt = min((solve(start*intercept) for start in [-2.,1.5]),key=lambda q:q.fun)
    w = opt.x
    for scale,strength in [(1.10,4.),(.67,3.)]:
        profile = [(0,scale,1.),(-4.5,1.4,.42),(3.8,1.5,-.22)]
        penalty = 6.
        w = solve(w).x
    # Small contrast step biases the envelope peak outward.
    w -= .105*intercept
    return w.astype('f')


def repair(images,teacher,restored,features,flow):
    beta,basis,noise = _temporal(teacher,features,flow)
    X = features.transpose(1,0,2,3).reshape(len(beta),-1)
    shape = teacher.shape
    rough = teacher+(beta@X).reshape(shape)
    B = (basis.T@X).reshape(-1,*shape)
    offset = _capsule(images,rough,B,noise)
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
    z = (acc/weight)[:,0].numpy()
    # The overlap loss sharpens the fitted head. Temper confident
    # shoulders of the profile while preserving its central slope.
    if noise < .18:
        radius2 = np.minimum(z*z,16.)
        z = z / (1 + radius2 * (.008 + .001*radius2))
    return expit(z)
