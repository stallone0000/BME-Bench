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
            x = rng.standard_normal((56, 8, 1000))
            f = np.fft.rfftfreq(1000, 1/200)
            x = np.fft.irfft(np.fft.rfft(x)/(1+(f/7)**2)**.62)
            x *= rng.uniform(10, 51, (56,8,1))/x.std()
            x = x.clip(-115,115)
            a = self.observables(Encoder()(x))
            target = x.reshape(56,8,250,4).mean(-1).transpose(1,0,2).reshape(8,-1,1)
            self.center = a.mean(1,keepdims=True)
            self.scale = a.std(1,keepdims=True)+1e-6
            h = self.design(a)
            ht = h.transpose(0,2,1)
            self.inverse = np.linalg.solve(ht@h + np.eye(h.shape[2])*.02,ht@target)
        v = self.design(self.observables(tokens))@self.inverse
        # Contact loss leaves unusually little intra-pool variation, even
        # where the inferred mean is biased by a nearby electrode transient.
        spread = np.linalg.norm(tokens[:,0,:,1],axis=-1).transpose(0,2,1)
        spread /= np.median(spread,axis=(0,2),keepdims=True)+1e-9
        return v.reshape(8,len(tokens),250).transpose(1,0,2), spread

    @staticmethod
    def observables(tokens):
        return tokens.transpose(4,0,2,3,1,5).reshape(8,-1,48).astype(float)

    def design(self,a):
        b = (a-self.center)/self.scale
        return np.concatenate((np.ones_like(b[:,:,:1]),b,b[:,:,:24]**2),2)
PY
cat > model/decoder.py <<'PY'
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline


def separate(x, spread, maps):
    # Broad field for ocular interference, constrained by both anterior leads.
    eye = np.array([1,.42,.17,.06]*2)
    A = np.column_stack((maps,eye))
    # Local channel quality from curvature and loss of variation.
    delta = np.diff(x,axis=2,prepend=x[:,:,:1])
    jump = maximum_filter1d(abs(delta),9,axis=2)
    power = uniform_filter1d(delta**2,17,axis=2).clip(0)
    quality = 1/(1+(jump/110)**6+(power/720)**2)
    # Suppress contact loss even near a discontinuity.
    flat = uniform_filter1d((spread < .23).astype(float),5,axis=2) > .59
    quality *= np.where(flat | (power<.6),.005,1)
    # Attenuate sharp spectral lines, retaining transient broadband activity.
    fft = np.fft.rfft(x)
    p = abs(fft)**2
    base = np.median(p[:,:,37:66],axis=2,keepdims=True)
    fft[:,:,37:66] /= (1+(p[:,:,37:66]/(base+1)/10)**2)**.45
    xb = np.fft.irfft(fft).transpose(0,2,1)
    # Estimate a repeatable extracerebral transient field. Null the known
    # spatial patterns first, then recover the component in their span from
    # cross-covariances. Downweight isolated changes and background rhythm.
    dx = xb[:,2:]-xb[:,:-2]
    dx = dx.reshape(-1,8)
    proj = np.eye(8)-A@np.linalg.pinv(A)
    perp = dx@proj
    power = np.linalg.norm(perp,axis=1)
    coherence = np.abs(dx).max(1)/(np.linalg.norm(dx,axis=1)+.1)
    keep = (power>np.percentile(power,90)) & (coherence<.82)
    cov = perp[keep].T@perp[keep]
    u = np.linalg.eigh(cov)[1][:,-1]
    drive = dx@u
    ids = keep & (abs(drive)>np.percentile(abs(drive),94))
    if ids.sum()>12:
        ratios = dx[ids]/drive[ids,None]
        direction = np.median(ratios,axis=0)
        for _ in range(3):
            resid = np.linalg.norm(ratios-direction,axis=1)
            direction = np.average(ratios,axis=0,weights=1/(.08+resid**2))
        # Correct attenuation of the least noisy spatial projection.
        direction += .075*(direction-u)
        A = np.column_stack((A,direction))
    q = quality.transpose(0,2,1)
    w = q
    # Penalize fitting a pulse outside transient runs. Infer quality from
    # sustained residuals as well as from individual observations.
    penalty = np.tile(np.diag([.023,.023,.033,.05][:A.shape[1]]),(len(x),250,1,1))
    for step in range(5):
        normal = np.einsum('btc,ci,cj->btij',w,A,A)
        rhs = (w*xb)@A
        v = np.linalg.solve(normal+penalty,rhs[...,None])[...,0]
        err = xb-v@A.T
        rms = np.sqrt(uniform_filter1d(err**2,11,axis=1).clip(0))
        w = q/(1+(err/21)**2+(rms/21)**3)
        if step == 0 and A.shape[1]==4:
            excursion = abs(v[:,:,3]-uniform_filter1d(v[:,:,3],11,axis=1))
            penalty[:,:,3,3] = .025+.85/(1+(maximum_filter1d(excursion,7,axis=1)/20)**6)
    return v[:,:,:2].transpose(0,2,1)


def bank(proto):
    # Dictionary with all four sampling phases and variable time dilation.
    f = CubicSpline(np.arange(-32,69),proto,extrapolate=False)
    offsets = np.arange(-40,84)
    scale = np.geomspace(.59,1.64,15)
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
    # Infer a subject-specific distribution of time dilation from clear peaks.
    scales = np.log(np.geomspace(.59,1.64,15)).repeat(4)
    chosen = scores.max(1).reshape(values.shape)
    scores = scores.reshape(*values.shape,-1)
    ii,jj = np.where((chosen==maximum_filter1d(chosen,17,axis=1)) & (chosen>40))
    observed = scales[scores[ii,jj].argmax(1)]
    mu = observed.mean() if len(ii)>6 else 0.
    spread = np.clip(observed.std(),.145,.235) if len(ii)>6 else .18
    prior = -.5*((scales-mu)/spread)**2

    # Fit separate residual amplitude and delay for the rebound.
    slow = np.clip((np.arange(124)-43)/9.,0,1)*wave
    shift = -np.gradient(slow,axis=1)
    def correction(basis, ridge):
        d = basis.reshape(-1,31,4).mean(-1)
        d[:,1:] -= .76*d[:,:-1].copy()
        return d/((d*d).sum(1,keepdims=True)+ridge)
    ds = correction(slow,.19)
    dt = correction(shift,.0028)

    def fit(window):
        # Marginalize four phases at each of three neighboring pool positions.
        seg = np.lib.stride_tricks.sliding_window_view(window,31)
        score = seg @ templates.T
        peak = score.max()
        if peak < 18 or peak < .43*np.linalg.norm(seg[1,7:18]):
            return np.zeros(132)
        logits = score.clip(0)**2/(2*5.8**2)+prior
        w = np.exp(logits-logits.max())
        w /= w.sum()
        mag = np.minimum(104.,score*1.022/norms)
        amp = (w*mag).sum()
        confidence = np.clip((peak-18)/10,0,1)*np.clip((amp-14)/10,0,1)
        err = seg[:,None,:] - (mag*norms)[:,:,None]*templates
        response = ((w*mag)@wave + (w*np.sum(err*ds,2))@slow
                    + (w*np.sum(err*dt,2))@shift)
        event = np.zeros(132)
        for k, part in enumerate(response):
            event[k*4:k*4+124] += part
        return event*confidence

    out = np.zeros((len(values),1120))
    for row,trace in enumerate(chosen):
        times = find_peaks(trace,height=18,distance=7)[0]
        # Revisit close events after removing neighbors on the observation grid.
        residual = padded[row].copy()
        events = {}
        order = times[np.argsort(-trace[times])]
        near = set()
        for left,right in zip(times,times[1:]):
            if right-left < 19:
                near.update((left,right))
        for t in list(order)+[u for u in order if u in near]:
            sl = slice(t-1,t+32)
            if t in events:
                residual[sl] += events[t][1]
            event = fit(residual[sl])
            projected = event.reshape(33,4).mean(1)
            projected[1:] -= .76*projected[:-1].copy()
            residual[sl] -= projected
            events[t] = event, projected
        for t,(event,_) in events.items():
            pos = (t-1)*4
            out[row,pos:pos+132] += event
    return out[:,40:1040]


def reconstruct(features,maps,prototype):
    v = separate(*features,maps)
    return np.stack([decode(v[:,s],prototype[s]) for s in range(2)],axis=1).clip(-112,112)
PY
