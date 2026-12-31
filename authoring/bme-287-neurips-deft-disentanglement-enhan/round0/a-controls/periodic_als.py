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
    # Alternating robust least squares over fields and electrode gain,
    # Huber reweighting with broadband-noise floor. Joint fit across bands.
    quality = good.astype(float)
    g = np.ones((n,1,m))
    t = np.arange(w)*2*np.pi/w
    basis = np.stack([np.ones(w),np.sin(t),np.cos(t)],1)
    for j in range(32):
        design = g[...,None]*a
        wt = (quality[...,None]*design).swapaxes(-1,-2)
        filt = np.linalg.solve(wt@design+np.eye(5)*1e-5,wt)
        predict = a@(filt@y)
        res = y-g[...,None]*predict
        rms = np.sqrt(np.mean(res*res,-1))
        quality = good*np.minimum(1,(np.sqrt(variance)*1.65+.03)/(rms+1e-6))
        num = quality*np.sum(y*predict,-1)
        den = quality*np.sum(predict**2,-1)
        system = basis.T @ (den.transpose(0,2,1)[...,None]*basis)
        rhs = num.transpose(0,2,1) @ basis
        coef = np.linalg.solve(system+np.diag([1,12,12]),(rhs+[1.,0.,0.])[...,None])
        update = np.clip(basis@coef[...,0].transpose(0,2,1),.32,3.)
        g = np.clip(g + 1.4*(update-g),.32,3.)
        g /= np.exp(np.mean(np.log(g),2,keepdims=True))
    design = g[...,None]*a
    wt = (quality[...,None]*design).swapaxes(-1,-2)
    filt = np.linalg.solve(wt@design+np.eye(5)*1e-5,wt)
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
    ref = calibration[2].astype(float)
    # Fit a population covariance in response coordinates with left/right
    # augmentation and small independent variations in each source.
    ref = np.concatenate([ref,ref[:,:,[2,1,0,5,4,3]]])
    examples = ref[:,3:14].reshape(len(ref),-1)
    mu = examples.mean(0)
    cov = .92*np.cov(examples.T)+.0025*np.eye(66)
    rest = np.r_[:3,14:16]
    r = z[:,rest]
    rvar = var[:,rest]
    s = np.median(r,1)
    for _ in range(3):
        wr = 1/(rvar + .16*(r-s[:,None])**2)
        s = (r*wr).sum(1)/wr.sum(1)
    vs = 1/wr.sum(1)
    scale = np.exp(.5*s[:,None])
    obs = ((z[:,3:14]-s[:,None])/scale).reshape(len(s),-1)
    v = (var[:,3:14]/scale**2).reshape(len(s),-1)
    eye = np.eye(66)
    col = np.tile(np.eye(6),(11,1))
    offset = (col*(vs/scale[:,0]**2)[:,None]) @ col.T
    for k in range(2):
        system = cov + offset + eye*v[...,None]
        alpha = np.linalg.solve(system,(obs-mu)[...,None])
        content = mu + (cov@alpha)[...,0]
        v = v + .12*(obs-content)**2
    style = s + vs/scale[:,0] * (col.T@alpha)[...,0]
    clean = np.broadcast_to(style[:,None],z.shape).copy()
    clean[:,3:14] += content.reshape(len(s),11,6)*np.exp(.5*style[:,None])
    # Partial phase lead for the downstream recurrent filter.
    clean[:,1:] += .085*np.diff(clean,axis=1)
    logp = np.log(np.clip(1/(.006+var*.4),20,150))
    return np.clip(clean[:,None],-5,5), np.clip(style,-2,2),logp
