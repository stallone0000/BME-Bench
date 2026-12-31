import numpy as np
from scipy.ndimage import gaussian_filter1d
from torch import nn


def sample(x, positions):
    # Interpolate all leads at patient-specific times.
    s = positions.clip(0,158.999)
    j = s.astype(int)
    f = (s-j)[...,None]
    i = np.arange(len(x))[:,None]
    return (1-f)*x[i,j]+f*x[i,j+1]


def morphology(x, rr):
    # Use the independent limb and precordial leads.
    x = x[:,:,[0,1,6,7,8,9,10,11]].astype(float)
    t = rr[:,None]/250
    rate = 160/t
    # The two QRS flanks are on different sides of the beat boundary.
    post = sample(x,rate*np.arange(0,.108,.004))
    pre = sample(x,159-rate*np.arange(0,.084,.004))
    base = .5*(pre[:,-5:].mean(1)+post[:,-5:].mean(1))
    p = post-base[:,None]
    q = pre-base[:,None]
    span = np.maximum(.22, np.maximum(p[:,:3].mean(1),0)
                      - np.minimum(0,gaussian_filter1d(p,1,axis=1).min(1)))
    # Width evidence invariant to chest attenuation.
    def width(y):
        u = np.abs(y/span[:,None]).clip(0,1.2)
        return np.median(u,axis=2)
    wave = np.column_stack((width(p),width(q)))
    # Reject broad common mode by comparing the recovery deflection
    # with flanking levels at comparable physical offsets.
    sm = gaussian_filter1d(x,3,axis=1,mode='nearest')
    noise = np.std(x[:,18:-18]-sm[:,18:-18],axis=1)
    reliable = noise < np.median(noise,axis=1,keepdims=True)*2.4
    times = np.arange(-.112,.113,.006)[None,:]+.32*np.sqrt(t)
    times = times.clip(.17,.68*t)
    lag = np.minimum(.122,t*.157)
    curve = (sample(sm,times*rate) -
             .5*(sample(sm,(times-lag)*rate)+sample(sm,(times+lag)*rate)))
    rel = curve/span[:,None]
    energy = np.mean(np.sort(abs(rel)*reliable[:,None],2)[:,:,1:7],axis=2)
    # Avoid mistaking the flanks of the T wave for its centre.
    energy *= np.exp(-.18*((times-.32*np.sqrt(t))/.080)**2)
    best = np.argmax(energy,1)
    idx = np.arange(len(x))
    peak = times[idx,best]
    # Joint recovery fit: share T timing across leads, allow independent
    # gain, baseline curvature and atrial overlap. Refine the peak with
    # a first-order shift of the fitted bell.
    clock = (np.arange(160)+.5)*(t+.004)/160-.002
    mask = (clock>.087)&(clock<t-.052)
    phase = (clock/t-.5)*2
    atrial = np.exp(-.5*((clock-t+.155)/.03)**2)
    for _ in range(2):
        d = (clock-peak[:,None])/.052
        bell = np.exp(-.5*d**2)
        design = np.stack([np.ones_like(phase),phase,phase**2,atrial,bell,bell*d],2)
        design *= mask[:,:,None]
        trans = design.transpose(0,2,1)
        coef = np.linalg.solve(trans@design + np.eye(6)*.003,trans@x)
        height = coef[:,4]/span
        shift = coef[:,5]/span
        offset = (height*shift*reliable).sum(1)/(.001+(height**2*reliable).sum(1))
        peak += .052*offset.clip(-.6,.6)
    full = (curve[idx,best]/span)
    # S trough delay in the anterior leads and the time scale of the R decline
    subset = p[:,:,2:5]/span[:,None,2:5]
    trough = np.argmin(gaussian_filter1d(subset,.85,axis=1),axis=1)
    shape = (p/span[:,None]).clip(-1,1)
    extra = np.column_stack((trough,shape[:,:16,2:5].mean(2),shape[:,:12,[0,1,5,6,7]].mean(2)))
    return np.column_stack((wave,extra)), peak, height, full, noise


class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        x = heartbeats_tensor.numpy()
        intervals = rr.numpy()
        n,b,h,w = x.shape
        blocks = [morphology(x[i:i+64].reshape(-1,h,w), intervals[i:i+64].ravel())
                  for i in range(0,n,64)]
        wave,peak,amp,broad,noise = [np.concatenate(v).reshape(n,b,-1) for v in zip(*blocks)]
        # Distinguish aberrant complexes from generally broad morphology
        # using repolarization polarity and duration within the same record.
        width = wave[:,:,6:13].mean(2,keepdims=True)
        ok = (amp[:,:,[0,1,5,6,7]].mean(2,keepdims=True)>0)
        ok &= width < 1.35*np.median(width,1,keepdims=True)
        ok[ok.sum(1)[:,0]<2] = True
        reliable = noise < np.median(noise,2,keepdims=True)*2.4
        def robust(a,mask=ok):
            y = np.where(mask,a,np.nan)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return .6*np.nanmedian(y,1)+.4*np.nanmean(y,1)
        r = intervals[:,:,None]/250
        # Only pool peaks consistent with the record's rate-corrected interval.
        corrected = peak/np.sqrt(r)
        valid = ok & (np.abs(corrected-np.median(corrected,1,keepdims=True)) < .045)
        ok[:] = np.where(valid.sum(1,keepdims=True)>=2,valid,ok)
        shape = robust(wave)
        timing = np.column_stack((r.mean(1),robust(peak),robust(peak/r),
                                  robust(peak/np.sqrt(r))))
        return shape, timing, robust(amp,reliable&ok), robust(broad,reliable&ok)
