import numpy as np

BANDS = [8,9,10,11,12,18,19,20,21,22]
REF = np.array([8.]*3+[5.]*3)

def estimate(eeg, maps):
    n,w,m,_ = eeg.shape
    a = maps.astype(float)[:,None]
    spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2)/200)
    band = spec[...,BANDS]
    y = np.stack([band.real,band.imag],axis=-1).reshape(n,w,m,20).astype(float)
    hf = np.mean(abs(spec[...,55:95])**2,-1)*10000
    floor = np.median(hf,(1,2),keepdims=True)
    good = (hf > floor*.05)&(hf < floor*3.8)
    variance = floor/20000
    wa = good[...,None]*a
    filt = np.linalg.solve(a.swapaxes(-1,-2)@wa+1e-4*np.eye(5),wa.swapaxes(-1,-2))
    x = filt@y
    power = np.sum(x[:,:,:3].reshape(n,w,3,2,10)**2,-1)
    noise = 10*variance*np.sum(filt[:,:,:3]**2,-1)
    power = power.transpose(0,1,3,2).reshape(n,w,6)
    noise = np.tile(noise,(1,1,2))
    z = .5*np.log(np.maximum(power-noise, .25)/REF**2)
    var = np.clip(.0004 + noise/(10*np.maximum(power-noise,.5)),.0002,.6)
    return z,var

def prepare(eeg,maps,calibration):
    z,var = estimate(eeg,maps)
    s = np.median(z[:,[0,1,2,14,15]],axis=1)
    return np.clip(z[:,None],-4,4), np.clip(s,-2,2),np.log(np.clip(1/var,1,500))
