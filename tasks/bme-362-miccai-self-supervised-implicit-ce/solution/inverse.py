import numpy as np
import torch
from torch.nn.functional import grid_sample
from scipy.optimize import minimize
from modules import spectrum


def initialize(raw, valid, m0, nav):
    # Bilinear registration has different derivatives on either side of a
    # pixel boundary. Score candidates on both sides before local refinement.
    from scipy.ndimage import shift
    pose = nav.copy()
    for i, (image, v) in enumerate(zip(raw, valid)):
        best = float('inf')
        for dy in (-.23, 0, .23):
            for dx in (-.23, 0, .23):
                candidate = nav[i]+[dy,dx]
                template = shift(m0, candidate, order=1, mode='nearest') * v
                scale = (template*image).sum() / max(1e-8,(template**2).sum())
                score = np.sum((template*scale-image)**2)
                if score < best:
                    best = score
                    pose[i] = candidate
    return pose


def register(raw, valid, m0, navigator):
    # Robust translation alignment with an unknown mean saturation for each shot.
    n, h, w = raw.shape
    rows, cols = np.mgrid[:h,:w]
    pose = navigator.copy()
    for step in range(9):
        dy, dx = (-pose).T
        iy = np.floor(dy).astype(int)
        ix = np.floor(dx).astype(int)
        v = (dy-iy)[:,None,None]
        u = (dx-ix)[:,None,None]
        r = (rows + iy[:,None,None]).clip(0,h-2)
        c = (cols + ix[:,None,None]).clip(0,w-2)
        a,b,d,e = m0[r,c],m0[r,c+1],m0[r+1,c],m0[r+1,c+1]
        top, bottom = a+(b-a)*u, d+(e-d)*u
        model = top + (bottom-top)*v
        avg = (raw*model).sum((1,2),keepdims=True)/(1e-9+(valid*model**2).sum((1,2),keepdims=True))
        residual = raw - avg*model
        weight = valid/(1+(residual/max(.064,.3*.62**step))**2)
        jac = np.stack([avg*(top-bottom),avg*((a-b)*(1-v)+(d-e)*v),model],1).reshape(n,3,-1)
        jw = jac * weight.reshape(n,1,-1)
        stepdir = np.linalg.solve(jw @ jac.transpose(0,2,1)+np.eye(3)*.001,
                                  jw @ residual.reshape(n,-1,1))
        pose += stepdir[:,:2,0].clip(-.25,.25)
    return np.clip(pose, navigator-.32, navigator+.32)


def deghost(raw, valid, m0, poses):
    from scipy.ndimage import shift
    # Detect replicas using support violations, then undo the small mixing.
    out = raw.copy()
    h = raw.shape[1]
    for i, v in enumerate(valid):
        ref = shift(m0, poses[i], mode='nearest', order=1)
        bg = (ref == 0) & v
        image = raw[i]
        den = np.sum(v*ref**2)
        model = image if den == 0 else np.where(v, image, ref*np.sum(image*ref)/den)
        candidates = np.arange(h//5, h-h//5+1)
        templates = np.stack([np.roll(model,k,axis=0)[bg] for k in candidates])
        dot = templates @ image[bg]
        norm = (templates**2).sum(1) + 1e-10
        best = np.argmax(dot**2/norm)
        if dot[best]**2/norm[best] > .003:
            amp = np.clip(dot[best]/norm[best],-.11,.11)
            lag = candidates[best]
            replica = np.roll(model,lag,axis=0)
            out[i] = v*(image - amp*replica + amp**2*np.roll(replica,lag,axis=0))
    return out


from threadpoolctl import threadpool_limits

@threadpool_limits.wrap(limits=1, user_api="blas")
def estimate(raw, valid, m0, offsets, navigator, calibration, sigma):
    torch.set_num_threads(1)
    start = register(raw, valid, m0, initialize(raw, valid, m0, navigator))
    raw = deghost(raw, valid, m0, start)
    start = register(raw, valid, m0, start)
    n,h,w = raw.shape
    mask = m0 > 0
    size = mask.sum()
    # Work in physical coordinates scaled to approximate diagonal curvature.
    init = np.array([.64,.034,.053,.12,0.,1.44])
    scale = np.array([.055,.033,.029,.021,.092,.19])
    # Spatial penalty on reference-grid differences. Reduce across M0 interfaces.
    idx = np.arange(h*w).reshape(h,w)
    links = np.concatenate([np.stack([a.ravel(),b.ravel()],1) for a,b in
                            [(idx[:-1],idx[1:]),(idx[:,:-1],idx[:,1:])]])
    links = links[mask.ravel()[links].all(1)]
    contrast = np.abs(np.diff(m0.ravel()[links],axis=1))
    weight = 1/(1+(contrast/.061)**2)
    weight = weight*np.array([1,1,1,1,0,1])+np.array([.08,.12,.12,.08,1,.1])
    penalty = np.array([.012,.004,.005,.008,.015,.052])
    position = np.cumsum(mask.ravel())-1
    left,right = position[links].T
    grid = np.stack(np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h)),axis=-1)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)
    tw, tp, base, sc, origin, m, y, ok, ppm, cal, nav, grid = map(tensor,
        (weight, penalty, init, scale, np.broadcast_to(init,(h,w,6)).copy(), m0,
         raw, valid, offsets, calibration, start, grid))
    mask_t = torch.from_numpy(mask)
    norm = tensor([2/(w-1),2/(h-1)])
    # Per-frame motion scale determined by visible contrast.
    intensity = (raw*valid).sum((1,2))/((valid*m0).sum((1,2))+1e-6)
    motion_sc = tensor(.009/np.maximum(.17,intensity[:,None]))

    def objective(flat):
        state = tensor(flat).requires_grad_()
        values = base + sc*state[:size*6].view(-1,6)
        pose = nav + motion_sc*state[size*6:].view(n,2)
        tissue = origin.clone()
        tissue[mask_t] = values
        z = spectrum(tissue, ppm, cal)
        coords = grid - (pose.flip(1)*norm)[:,None,None,:]
        pred = grid_sample((m*z)[:,None], coords, align_corners=True)[:,0]
        error = (pred-y)*ok/sigma
        fit = 4*(torch.sqrt(1+error.square()*.25)-1).sum()
        diff = (values[left]-values[right])/tp
        reg = (tw*(torch.sqrt(1+diff.square())-1)).sum()
        prior = ((values-base)/tensor([.11,.028,.035,.07,.24,.36])).square().sum()
        loss = fit + reg + .25*prior
        loss.backward()
        return loss.item(), state.grad.numpy().astype(float)

    opt = minimize(objective, np.zeros(size*6+n*2), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=82, maxcor=9, ftol=2e-8))
    result = np.zeros((h,w,6))
    p = init + scale*opt.x[:size*6].reshape(-1,6)
    p = p.clip([.5,0,0,0,-.32,1],[.82,.13,.14,.24,.32,2])
    p[:,1:4] *= np.minimum(1,(.997-p[:,:1])/(1e-12+p[:,1:4].sum(1,keepdims=True)))
    result[mask] = p
    poses = start + motion_sc.numpy()*opt.x[size*6:].reshape(n,2)
    return result, poses.clip(navigator-.32,navigator+.32).clip(-1.8,1.8)
