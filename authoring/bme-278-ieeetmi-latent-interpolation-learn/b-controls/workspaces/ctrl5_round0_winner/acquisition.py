"""Shot synchronization, robust complex combination and magnitude recovery."""
import numpy as np
from itertools import combinations
import torch


def synchronize(raw, shot, sigma):
    # Work on one half plane, with four observations per coefficient.
    n, t = raw.shape[-1], raw.shape[1]
    f = np.fft.fftfreq(n)
    yy, xx = np.meshgrid(f, f, indexing="ij")
    y, x = np.nonzero(((xx>0)|((xx==0)&(yy>0))) & (np.hypot(xx,yy)<.39))
    obs = np.stack([raw[r][:,sign*y,sign*x] if sign==1 else
                    raw[r][:,-y,-x].conj() for sign in (1,-1) for r in range(2)])
    ids = np.array([shot[r,sign*y]+3*r*(shot[r,sign*y]!=0)
                    for sign in (1,-1) for r in range(2)])
    freq = 2*np.pi*np.stack([yy[y,x],xx[y,x]],1)
    amp = np.abs(obs)
    valid = amp < (np.median(amp,axis=0)+4*sigma)
    edge = []
    for i,j in combinations(range(4),2):
        cross = obs[i].conj()*obs[j]
        weight = valid[i]*valid[j]
        cross *= weight
        edge.append((ids[i],ids[j],cross))
    # Integer correlation surfaces. Pin both reference shots at the origin.
    maps = np.zeros((7,7,n,n),complex)
    for a,b,c in edge:
        v = c.sum(0)
        v *= np.minimum(1., t*.06/(np.abs(v)+1e-9))
        maps[a,b,y,x] += v
    maps += maps.swapaxes(0,1).conj()
    score = np.fft.fft2(maps).real
    dy,dx = np.mgrid[-5:6,-5:6].reshape(2,-1)
    q = np.zeros((7,2),int)
    order = [0]
    while len(order)<7:
        rest = np.setdiff1d(np.arange(7),order)
        best = []
        for j in rest:
            z = sum(score[j,i,dy-q[i,0],dx-q[i,1]] for i in order)
            best.append((z.max(),j,z.argmax()))
        _,j,k = max(best)
        q[j] = dy[k],dx[k]
        order.append(j)
    for _ in range(3):
        for j in order[1:]:
            z = sum(score[j,i,dy-q[i,0],dx-q[i,1]] for i in range(7) if i!=j)
            k = z.argmax()
            q[j] = dy[k],dx[k]
    # Refine phase slopes using robust circular regression on graph edges.
    a,b,c = [np.concatenate(v,axis=-1) for v in zip(*edge)]
    D = ((np.eye(7)[a,1:]-np.eye(7)[b,1:])[:,:,None]*
         np.tile(freq,(6,1))[:,None,:]).reshape(-1,12)
    keep = (np.max(np.abs(c),axis=0)>6*sigma**2)&(a!=b)
    D = np.ascontiguousarray(D[keep])
    c = c[:,keep]
    p = np.tile(q[1:].reshape(1,-1),(t,1)).astype(float)
    phase = np.arange(t)*2*np.pi/t
    basis = np.stack([np.ones(t),np.cos(phase),np.sin(phase)],1)
    projector = basis @ np.linalg.pinv(basis)
    for bandwidth in (.9,1.25,1.9,3.,3.,3.,3.):
        residual = np.angle(c*np.exp(-1j*(p@D.T)))
        w = np.abs(c)*np.minimum(1.,bandwidth/(np.linalg.norm(D,axis=1)+1e-6))**4
        w /= 1+(residual/1.15)**4
        h = (D.T*w[:,None,:])@D
        rhs = (residual*w)@D
        dp = np.linalg.solve(h+np.eye(12)*.001,rhs[...,None])[...,0]
        p = projector @ (p+dp)
    return np.pad(p.reshape(t,6,2),((0,0),(1,0),(0,0)))


def combine(raw, shot, sigma, motion):
    n = raw.shape[-1]
    v = np.fft.fftfreq(n)
    corrected = []
    for r in range(2):
        ids = shot[r]+3*r*(shot[r]!=0)
        dy,dx = motion[:,ids].transpose(2,0,1)[...,None]
        phase = 2*np.pi*(dy*v[:,None]+dx*v)
        corrected.append(raw[r]*np.exp(1j*phase))
    c = np.array(corrected)
    i = (-np.arange(n))%n
    allc = np.concatenate([c,c[:,:,i][:,:,:,i].conj()])
    med = np.median(allc.real,0)+1j*np.median(allc.imag,0)
    dev = np.abs(allc-med)
    w = 1/(1+(dev/(3.7*sigma))**8)
    avg = (allc*w).sum(0)/w.sum(0)
    # DC is real and self-conjugate. Its imaginary component is a noise-only
    # measurement, useful when the two repeats disagree.
    dc = c[:, :, 0, 0]
    clean = np.argmin(np.abs(dc.imag), axis=0)
    disagree = np.abs(dc[0]-dc[1]) > 5*sigma
    avg[:,0,0] = np.where(disagree, dc.real[clean, np.arange(len(clean))], dc.real.mean(0))
    return np.fft.ifft2(avg,norm='ortho').real


def denoise(img, sigma):
    # Overlap-add separable transform shrinkage with pilot-based Wiener gains.
    from scipy.fft import dctn, idctn
    from scipy.ndimage import uniform_filter
    padded = np.pad(img,((0,0),(8,8),(8,8)),mode='reflect')
    blocks = np.lib.stride_tricks.sliding_window_view(padded,(8,8),axis=(1,2))
    z = dctn(blocks[:,::2,::2],axes=(-2,-1),norm='ortho')
    power = uniform_filter(z*z,(1,3,3,1,1))
    noise = sigma*sigma
    gain = np.maximum(0,1-1.22*noise/(power+1e-10))
    gain[...,0,0] = 1.
    est = idctn(z*gain,axes=(-2,-1),norm='ortho')
    acc = np.zeros_like(padded)
    for y in range(8):
        for x in range(8):
            acc[:,y:y+73:2,x:x+73:2] += est[...,y,x]
    return acc[:,8:-8,8:-8]/16


def recover(k, shot, sigma):
    out = []
    for j in range(k.shape[1]):
        motion = synchronize(k[:,j],shot[:,j],sigma)
        img = combine(k[:,j],shot[:,j],sigma,motion)
        out.append(denoise(img,sigma/np.sqrt(2)))
    return torch.tensor(np.array(out),dtype=torch.float32).clamp(0,1)
