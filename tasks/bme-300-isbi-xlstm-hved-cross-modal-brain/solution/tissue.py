"""Spatially regularized inverse of a multi-contrast partial-volume acquisition."""
import torch
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.special import softmax, expit


def smooth(x, width):
    return gaussian_filter(x, (0,width,width,width), truncate=3)


def geometry(weights):
    coords = np.indices(weights.shape,dtype='f').reshape(3,-1)
    w = weights.ravel()/max(1.,weights.sum())
    center = coords@w
    offset = coords-center[:,None]
    moment = (offset*w)@offset.T
    moment = .77*moment + .23*np.eye(3)*moment.trace()/3
    metric = np.linalg.inv(moment+np.eye(3)*.1).astype('f')
    r = np.sqrt((offset*(metric@offset)).sum(0)/5)
    return r.reshape(weights.shape)


def anatomical(d, std, sig, context, local):
    # Locate the connected lesion envelope and estimate its principal axes.
    shape = d.shape[1:]
    mid = np.indices(shape,dtype='f')-(np.array(shape,dtype='f')[:,None,None,None]-1)/2
    radius = np.linalg.norm(mid,axis=0)
    coarse = smooth(d, .8)
    deviations = ((coarse/(std+.015))**2).sum(0)
    scale = np.sqrt(((sig[2,:,None,None,None]/(std+.015))**2).sum(0))
    far = np.sqrt(deviations)/(scale+.01)
    activity = expit(10*(far-.44)) * expit((11.7-radius)*2)
    support = gaussian_filter(activity,.7)>.5
    cc,n = label(support)
    if n:
        largest = np.bincount(cc.ravel())[1:].argmax()+1
        support = cc==largest
    mass = gaussian_filter(support.astype('f'),1)
    envelope = geometry(mass + .04*expit((8-radius)*2))
    # Central necrosis and enhancement can change the apparent centroid.
    score = np.sqrt((((coarse-sig[2,:,None,None,None])/(std+.02))**2).sum(0))
    core = expit(3*(score-1.3))*expit(16*(.77-envelope))
    core_rad = geometry(core+.32*expit(16*(.66-envelope)))
    # Recenter the inner compartments using departures from the edema
    # prototype, with saturation so that the cavity cannot dominate.
    departures = expit((score-1.01)*4)*expit(24*(.76-envelope))
    seed = departures + .12*expit(18*(.64-envelope))
    for _ in range(3):
        center = (mid*seed).sum((1,2,3))/max(1.,seed.sum())
        dist = np.linalg.norm(mid-center[:,None,None,None],axis=0)
        seed = (departures+.12)*expit(3*(5.8-dist))
    extent = np.clip((support.sum()*(.75/np.pi))**(1/3),7.7,9.2)
    depth = .18*envelope + .12*.66*core_rad + .70*dist/extent
    depth = depth.astype('f')
    weights = np.stack([
        expit(15*(envelope-.98)),
        expit(20*(.46-depth)),
        expit(18*(depth-.66))*expit(15*(1-envelope)),
        expit(19*(depth-.435))*expit(20*(.665-depth)),
        .7*expit(22*(.255-depth))])
    logp = np.log(.000005+weights)
    logp[[1,3,4]] -= 10*np.maximum(0,depth-.81)
    logp[0] -= 4*np.maximum(0,.72-envelope)
    logp += .36*np.log(.04+context)
    logp += .13*np.log(.04+local)
    return logp, envelope


def estimate(delta, sd, present, signature, psf, local, context):
    use = present.numpy()
    d = delta.numpy()[use]
    std = sd.numpy()[use]
    sig = signature.numpy()[:,use]
    prior, radius = anatomical(d,std,sig,context.numpy(),local.numpy())
    # Restrict the inverse to tissue in or close to the detected abnormality.
    active = radius<1.55
    roi = (slice(None),)+tuple(slice(a.min(),a.max()+1) for a in np.where(active))
    y, u, prior = d[roi], std[roi], prior[roi]
    s = sig[:,:,None,None,None]
    w = 1/(u**2+.019**2)
    start = -.5*(((smooth(y,.5)-s)**2)*w).sum(1)
    prob = softmax(.48*start+prior,axis=0)
    # Minimize the expected data cost, including the diagonal variance
    # correction from the categorical tissue uncertainty at each voxel.
    import ctypes as ct
    solver = ct.CDLL('/workspace/sweep.so').sweep
    solver.argtypes = [ct.c_int]*5 + [ct.c_void_p]*7
    solver.restype = None
    def pad(v):
        return np.ascontiguousarray(np.pad(v,((0,0),(3,3),(3,3),(3,3)),mode='edge'),dtype='f')
    def predict(p):
        return (sig.T@p.reshape(5,-1)).reshape(y.shape)
    impulse = np.zeros((17,)*3,dtype='f')
    impulse[8,8,8] = 1
    kernel = gaussian_filter(gaussian_filter(impulse,psf),psf)[5:12,5:12,5:12].copy()
    usable = radius[roi[1:]] < 1.43
    prob[:,~usable]=0
    prob[0,~usable]=1
    field = pad(smooth(y-smooth(predict(prob),psf),psf))
    padded = pad(prob)
    indices = np.flatnonzero(np.pad(usable,3)).astype(np.int32)
    prec = 1/(np.mean(u*u,axis=(1,2,3))+.012**2)
    buffers = [indices,padded,pad(prior*.8),sig.copy(),prec.copy(),field,kernel]
    assert all(a.flags.c_contiguous and a.itemsize==4 for a in buffers)
    solver(*padded.shape[1:],len(y),len(indices),*[a.ctypes.data for a in buffers])
    prob = padded[:,3:-3,3:-3,3:-3]
    norm = np.linalg.norm(sig,2)**2
    shape = prob.shape
    # Fit blurred tissue fractions to reliable observed residuals.
    hard = softmax(np.log(.0001+prob)*2.1,axis=0)
    q = smooth(.75*prob+.25*hard,psf)
    f = q.copy()
    step = 1/(norm*w.max(0)+95)
    for _ in range(6):
        r = w*(y-predict(f))
        f += step*((sig@r.reshape(len(y),-1)).reshape(shape)+95*(q-f))
        shift = (np.sort(f,axis=0)[::-1].cumsum(0)-1)/np.arange(1,6,dtype='f')[:,None,None,None]
        f = np.maximum(f-shift.max(0),0)
    def fill(v):
        p = torch.zeros_like(local)
        p[0] = 1.
        p[roi] = torch.from_numpy(v).float().clamp(0,1)
        return p
    return fill(f),fill(prob)
