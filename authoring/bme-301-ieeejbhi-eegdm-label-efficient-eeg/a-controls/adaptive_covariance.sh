#!/bin/bash
set -eu
cd /workspace
sed -i '/    # Downstream extension/,$d' model/classifier.py
cat >> model/classifier.py <<'PY'

    # Downstream extension
    def fuse(self, tokens, maps, prototype):
        # Fit a channel-conditioned inverse on probe voltages once per process.
        if not hasattr(self, 'inverse'):
            from encoder import Encoder
            rng = np.random.default_rng(192)
            x = rng.standard_normal((32, 8, 1000))
            f = np.fft.rfftfreq(1000, 1/200)
            x = np.fft.irfft(np.fft.rfft(x)/(1+(f/7)**2)**.62)
            x *= rng.uniform(10, 51, (32,8,1))/x.std()
            x = x.clip(-115,115)
            a = self.observables(Encoder()(x))
            target = x.reshape(32,8,250,4).mean(-1).transpose(1,0,2).reshape(8,-1,1)
            self.center = a.mean(1,keepdims=True)
            self.scale = a.std(1,keepdims=True)+1e-6
            h = self.design(a)
            ht = h.transpose(0,2,1)
            self.inverse = np.linalg.solve(ht@h + np.eye(h.shape[2])*.02,ht@target)
        v = self.design(self.observables(tokens))@self.inverse
        return v.reshape(8,len(tokens),250).transpose(1,0,2)

    @staticmethod
    def observables(tokens):
        return tokens.transpose(4,0,2,3,1,5).reshape(8,-1,48).astype(float)

    def design(self,a):
        b = (a-self.center)/self.scale
        return np.concatenate((np.ones_like(b[:,:,:1]),b),2)
PY
cat > model/decoder.py <<'PY'
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline


def separate(x, maps):
    # Broad field for ocular interference, constrained by both anterior leads.
    eye = np.array([1,.42,.17,.06]*2)
    A = np.column_stack((maps,eye))
    # Local channel quality from curvature and loss of variation.
    delta = np.diff(x,axis=2,prepend=x[:,:,:1])
    jump = maximum_filter1d(abs(delta),9,axis=2)
    power = uniform_filter1d(delta**2,17,axis=2).clip(0)
    quality = 1/(1+(power/530)**2+(jump/102)**6)
    quality *= np.where(power<.6,.005,1)
    # Attenuate sharp spectral lines, retaining transient broadband activity.
    fft = np.fft.rfft(x)
    p = abs(fft)**2
    base = np.median(p[:,:,37:66],axis=2,keepdims=True)
    fft[:,:,37:66] /= (1+(p[:,:,37:66]/(base+1)/10)**2)**.45
    xb = np.fft.irfft(fft).transpose(0,2,1)
    # Regularized generalized least squares. Use the covariance of innovations
    # to suppress repeatable transient fields outside the calibrated subspace.
    d = np.diff(xb,axis=1).reshape(-1,8).clip(-55,55)
    C = d.T@d/len(d)
    W = np.linalg.inv(C + np.eye(8)*.095*np.trace(C)/8)
    W *= 8/np.trace(W)
    q = quality.transpose(0,2,1)
    w = q
    for _ in range(4):
        wa = np.sqrt(w)[...,None]*A
        atw = wa.swapaxes(-1,-2)@W
        normal = atw@wa
        rhs = (atw@(np.sqrt(w)*xb)[...,None])[...,0]
        v = np.linalg.solve(normal+np.diag([.05,.05,.025]),rhs[...,None])[...,0]
        err = xb-v@A.T
        w = q/(np.maximum(1,abs(err)/12))
    return v[:,:,:2].transpose(0,2,1)


def bank(proto):
    # Dictionary with all four sampling phases and variable time dilation.
    f = CubicSpline(np.arange(-32,69),proto,extrapolate=False)
    offsets = np.arange(-40,84)
    scale = np.geomspace(.59,1.64,9)
    grid = (offsets[None,None,:]-np.arange(4)[None,:,None])/scale[:,None,None]
    wave = np.nan_to_num(f(grid)).reshape(-1,124)
    short = wave.reshape(-1,31,4).mean(-1)
    diff = short.copy()
    diff[:,1:] -= .76*short[:,:-1]
    norms = np.linalg.norm(diff,axis=1)
    return wave,diff/norms[:,None],norms


def decode(values,proto):
    wave,templates,norms = bank(proto)
    signal = values.copy()
    signal[:,1:] -= .76*values[:,:-1]
    padded = np.pad(signal,((0,0),(10,20)))
    patches = np.lib.stride_tricks.sliding_window_view(padded,31,axis=1)
    scores = patches.reshape(-1,31).copy()@templates.T
    idx = scores.argmax(1)
    chosen = scores[np.arange(len(scores)),idx].reshape(values.shape)
    indices = idx.reshape(values.shape)
    out = np.zeros((len(values),1120))
    for row,trace in enumerate(chosen):
        for t in find_peaks(trace,height=20,distance=15)[0]:
            k = indices[row,t]
            amp = trace[t]/norms[k]
            seg = patches[row,t]
            # Reject isolated contact transitions and oscillatory impostors.
            proj = trace[t]/(np.linalg.norm(seg[7:18])+1e-6)
            if proj<.51 or amp<18:
                continue
            amp *= np.clip((trace[t]-18)/14,.0,1)
            out[row,t*4:t*4+124] += min(amp*1.025,105)*wave[k]
    return out[:,40:1040]


def reconstruct(features,maps,prototype):
    v = separate(features,maps)
    return np.stack([decode(v[:,s],prototype[s]) for s in range(2)],axis=1).clip(-112,112)
PY
