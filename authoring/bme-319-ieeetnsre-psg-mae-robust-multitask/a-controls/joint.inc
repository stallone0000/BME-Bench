    def encode(self, patches, mask, witness):
        import torch
        from model.PSG_Decoder import synthesis
        y = patches.numpy().astype('d').reshape(-1,10,5,300).transpose(0,2,1,3).reshape(-1,5,3000)
        for x, m, w in zip(y, mask.numpy(), witness.numpy()):
            restore(x, m, w.astype('d'))
        blocks = y.reshape(-1,5,10,300).transpose(0,2,1,3).reshape(-1,5,300)
        return torch.from_numpy(blocks).float() @ synthesis()


import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import solveh_banded
from threadpoolctl import threadpool_limits
_single_blas = threadpool_limits(limits=1, user_api="blas")


def spectral():
    # Approximate inverse standard deviations for each physiological source.
    f = np.arange(300)/6.
    eeg = np.interp(f,[0,4,15,16,29,31],[.036,.055,.085,.32,.48,1])
    eye = np.interp(f,[0,3,4,15,17,31],[.012,.02,.39,.52,.94,1])
    jaw = np.interp(f,[0,14,16,38,40],[1,1,.051,.051,1])
    air = np.interp(f,[0,1,3,4],[.004,.008,.22,1])
    return np.stack([eeg,eeg,eye,jaw,air])


WEIGHT = spectral()


def smooth(num, den):
    # Curvature penalty for the front-end gain, natural endpoints.
    n = len(num)
    mat = np.zeros((3,n))
    stiffness = 4200.
    mat[0] = den + .002
    mat[0,:-2] += stiffness
    mat[0,1:-1] += 4*stiffness
    mat[0,2:] += stiffness
    mat[1,:-2] -= 2*stiffness
    mat[1,1:-1] -= 2*stiffness
    mat[2,:-2] = stiffness
    return solveh_banded(mat, num+.002, lower=True, check_finite=False).clip(.12,2.5)


def restore(x, m, w):
    design = np.lib.stride_tricks.sliding_window_view(np.pad(w,(8,3)),12)[:,::-1].copy()
    visible = m[:,::300].astype(bool)
    source = dct(x.reshape(5,10,300), norm='ortho') * WEIGHT[:,None]
    white = idct(source, norm='ortho').reshape(5,-1)
    gain = np.ones(3000)
    for iteration in range(6):
        # Solve the path conditional on current gain in the noise metric.
        basis = dct((design*gain[:,None]).reshape(10,300,12), axis=1, norm='ortho')
        gram = np.empty((5,12,12))
        rhs = np.empty((5,12))
        for c, keep in enumerate(visible):
            a = (basis[keep]*WEIGHT[c,:,None]).reshape(-1,12)
            b = source[c,keep].ravel()
            gram[c] = a.T @ a
            rhs[c] = a.T @ b
        # Rank-one denoising of the spectral ridge fits. Weight by
        # per-channel availability and normalize unknown lead strengths.
        ridge = .08*np.eye(12)
        fits = np.stack([np.linalg.solve(g+ridge, b) for g,b in zip(gram,rhs)])
        fits /= np.maximum(np.linalg.norm(fits,axis=1,keepdims=True),1e-8)
        confidence = np.sqrt(visible.sum(1))*np.array([.8,.8,1.,.55,1.])
        h = np.linalg.svd(fits*confidence[:,None],full_matrices=False)[2][0]
        scales = (rhs @ h) / (np.einsum('i,kij,j->k',h,gram,h) + 1e-8)
        raw = m*scales[:,None]*np.einsum('ij,j->i',design,h)
        # Local linearization of the whitened residual. Use all available
        # traces on this converter even through patch membership changes.
        def whiten(y):
            return idct(dct(y.reshape(5,10,300),norm='ortho')*WEIGHT[:,None],
                        norm='ortho').reshape(5,-1)
        slope = whiten(raw)
        residual = white - whiten(raw*gain)
        den = (slope*slope).sum(0)
        gain = smooth((slope*residual).sum(0) + gain*den, den)
    x -= raw*gain
