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
    # Alternating generalized ridge and smooth time-varying gain.
    # Independent paths handle channel-specific nonstationarity.
    design = np.lib.stride_tricks.sliding_window_view(np.pad(w,(8,3)),12)[:,::-1].copy()
    for c in range(5):
        keep = m[c].astype(bool)
        rows = design[keep]
        weight = WEIGHT[c]
        def whiten(y):
            return idct(dct(y.reshape(-1,300), norm='ortho')*weight, norm='ortho').ravel()
        source = dct(x[c,keep].reshape(-1,300), norm='ortho')*weight
        white = idct(source, norm='ortho').ravel()
        gain = np.ones(3000)
        for _ in range(6):
            a = dct((rows*gain[keep,None]).reshape(-1,300,12), axis=1,norm='ortho')
            a = (a*weight[:,None]).reshape(-1,12)
            h = np.linalg.solve(a.T@a + .02*np.eye(12), a.T@source.ravel())
            raw = np.einsum('ij,j->i',rows,h)
            slope = whiten(raw)
            res = white - whiten(raw*gain[keep])
            den = np.zeros(3000)
            num = np.zeros(3000)
            den[keep] = slope*slope
            num[keep] = res*slope
            gain = smooth(num+gain*den,den)
        x[c,keep] -= raw*gain[keep]
