    def encode(self, patches, mask, witness):
        import torch
        from multiprocessing import get_context
        data = patches.numpy().reshape(-1,2,10,5,300).transpose(0,1,3,2,4)
        data = data.reshape(-1,2,5,3000)
        obs = mask.numpy().reshape(-1,2,5,3000)
        monitors = witness.numpy().reshape(-1,2,3000)
        epochs = list(zip(data, obs, monitors))
        with threadpool_limits(limits=1, user_api="blas"):
            if len(epochs) < 16:
                rows = list(map(process_epoch, epochs))
            else:
                # Independent CPU jobs in acquisition order. Workers use
                # NumPy/SciPy only and exit at the end of each batch.
                with get_context("fork").Pool(2) as workers:
                    rows = workers.map(process_epoch, epochs, chunksize=4)
        return torch.from_numpy(np.stack(rows).reshape(-1,5,240))


def process_epoch(epoch):
    x, m, w = epoch
    z = separate(x.astype(float), m, w.astype(float))
    return np.ascontiguousarray(pack(z, m), dtype=np.float32)


import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def spectral():
    # Approximate inverse standard deviations for each physiological source.
    f = np.arange(300)/6.
    eeg = np.interp(f,[0,4,15,17,27,31,35,39],[.033,.048,.073,.15,.19,.4,.82,1])
    eye = np.interp(f,[0,3,5,14,17,21,26,31],[.012,.023,.14,.21,.43,.73,.94,1])
    jaw = np.interp(f,[0,10,12,14,16,34,37,39,43],[1,.94,.7,.17,.05,.05,.14,.32,1])
    air = np.interp(f,[0,1,2.6,3.5,5],[.005,.012,.16,.4,1])
    return np.stack([eeg,eeg,eye,jaw,air])


WEIGHT = spectral()


def smooth(num, den):
    # Curvature penalty for the front-end gain, natural endpoints.
    n = len(num)
    mat = np.zeros((3,n))
    stiffness = 12000.
    mat[0] = den + .002
    mat[0,:-2] += stiffness
    mat[0,1:-1] += 4*stiffness
    mat[0,2:] += stiffness
    mat[1,:-2] -= 2*stiffness
    mat[1,1:-1] -= 2*stiffness
    mat[2,:-2] = stiffness
    return solveh_banded(mat, num+.002, lower=True, check_finite=False).clip(.12,2.5)



def estimate_return(residual, indices):
    # High-frequency cross-spectra identify the signed rejection factors
    # on a graph with edges only between simultaneously measured leads.
    spec = dct(residual.reshape(5,10,300), norm='ortho')
    tail = spec[:,:,253:].transpose(1,0,2)
    cov = tail @ tail.transpose(0,2,1) / tail.shape[-1]
    gather = np.eye(10)[indices.T]
    pooled = (gather.transpose(0,2,1) @ cov @ gather).sum(0)
    np.fill_diagonal(pooled, 0)
    loading = np.linalg.eigh(pooled)[1][:,-1]
    # Alternating weighted rank-one completion, omitting self-powers.
    for _ in range(14):
        a = loading[indices.T]
        power = (a*a).sum(1)
        num = (cov @ a[:,:,None]).squeeze(2) - cov.diagonal(axis1=1,axis2=2)*a
        den = power[:,None] - a*a
        # Each patch has its own return variance, which would otherwise
        # masquerade as a change of lead sensitivity at every switch.
        var = (a*num).sum(1) / ((a*a*den).sum(1)+1e-12)
        den = den * np.maximum(var[:,None], .001)
        updated = (gather.transpose(0,2,1) @ np.stack((num,den),2)).sum(0)
        u = updated[:,0] / (updated[:,1]+1e-12)
        loading += u / (np.linalg.norm(u)+1e-12)
        loading /= np.linalg.norm(loading)+1e-12
    b = loading[indices][:,:,None]
    # Profile the unknown field against each lead's physiological variance.
    weights = WEIGHT[:,None,:]**2
    # Refine the mixing ratios using in-band evidence too. Profile out
    # the common disturbance before each weighted regression.
    for _ in range(3):
        field = (spec*b*weights).sum(0) / ((b*b*weights).sum(0)+.001)
        n = (spec*field*weights).sum(2)
        d = (field**2*weights).sum(2)
        numerator = np.bincount(indices.ravel(), n.ravel(), minlength=10)
        denominator = np.bincount(indices.ravel(), d.ravel(), minlength=10)
        prior = .15 * denominator.mean() + 1e-9
        b = ((numerator+prior*loading)/(denominator+prior))[indices][:,:,None]
    field = (spec*b*weights).sum(0) / ((b*b*weights).sum(0)+.001)
    return idct(b*field, norm='ortho').reshape(5,-1)


def white(x):
    return idct(dct(x.reshape(5,10,300),norm='ortho')*WEIGHT[:,None],
                norm='ortho').reshape(5,-1)


def separate(x, m, w):
    design = np.lib.stride_tricks.sliding_window_view(np.pad(w,((0,0),(8,3))),12,axis=1)
    design = design.transpose(1,0,2).reshape(3000,24).copy()
    indices = np.arange(5)[:,None] + 5*m[1,:,::300].astype(int)
    latent = np.zeros((5,3000))
    gain = np.ones((2,3000))
    paths = np.empty((2,24))
    pickup = np.zeros_like(x)
    for iteration in range(8):
        for bank in range(2):
            obs = m[bank]
            source = dct((x[bank]-obs*latent).reshape(5,10,300), norm='ortho') * WEIGHT[:,None]
            target = idct(source, norm='ortho').reshape(5,-1)
            g = gain[bank]
            basis = dct((design*g[:,None]).reshape(10,300,24),axis=1,norm='ortho')
            gram = np.empty((5,24,24))
            rhs = np.empty((5,24))
            for c, keep in enumerate(obs[:,::300].astype(bool)):
                a = (basis[keep]*WEIGHT[c,:,None]).reshape(-1,24)
                gram[c] = a.T @ a
                rhs[c] = a.T @ source[c,keep].ravel()
            ridge = 1e-5*np.eye(24)
            h = paths[bank]
            if iteration == 0:
                h = np.linalg.solve(gram[4] + ridge,rhs[4])
            for _ in range(3):
                scales = (rhs @ h) / (np.einsum('i,kij,j->k',h,gram,h)+1e-8)
                lhs = np.einsum('k,kij->ij',scales**2,gram)
                h = np.linalg.solve(lhs+ridge,scales @ rhs)
            paths[bank] = h
            raw = obs*scales[:,None]*(design @ h)
            slope = white(raw)
            den = (slope*slope).sum(0)
            residual = target - white(raw*g)
            gain[bank] = smooth((slope*residual).sum(0) + g*den, den)
            pickup[bank] = raw*gain[bank]
        residual = (x-pickup).sum(0)
        if iteration >= 1:
            latent = estimate_return(residual, indices)
    return residual-latent


def pack(y, m):
    # Whole-lead filtering before patch coding avoids artificial switch edges.
    s = dct(y, norm='ortho')
    f = np.arange(3000)/60
    level = np.median(s[:,2580:]**2, axis=1,keepdims=True)/.455
    power = gaussian_filter1d(s*s, 14,axis=1)
    gain = np.clip(1-1.15*level/(power+1e-10),0,1)
    gain[4] = np.maximum(gain[4], 1/(1+(f/1.35)**12))/(1+(f/3.05)**20)
    clean = idct(s*gain,norm='ortho')
    clean -= .65*np.median(clean,axis=1,keepdims=True)
    clean /= clean.std(axis=1,keepdims=True).clip(.5,2)
    co = dct(clean.reshape(5,10,300),norm='ortho')[:,:,:240].copy()
    priority = (np.abs(co)*np.array([1.,1.,1.08,1.,2.4])[:,None,None]).transpose(1,0,2).reshape(10,-1)
    drop = np.argpartition(priority, -570, axis=1)[:,:-570]
    np.put_along_axis(priority,drop,0,axis=1)
    priority.flat[np.argpartition(priority.ravel(),-5000)[:-5000]] = 0
    co *= priority.reshape(10,5,240).transpose(1,0,2)>0
    return (co[None]*m[:,:,::300,None]).transpose(0,2,1,3)
