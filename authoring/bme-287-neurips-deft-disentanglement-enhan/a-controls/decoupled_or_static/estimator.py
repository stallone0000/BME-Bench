import numpy as np
from itertools import permutations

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
    gram = y @ y.swapaxes(-1,-2)
    # Estimate reciprocal contact gains in the sensor null space. Allow smooth
    # deviations over the trial. The geometric normalization fixes scale.
    # Independent endpoints allow settling or ramps in addition to cyclic motion.
    tau = np.linspace(-1., 1., w)
    basis = np.column_stack((np.ones(w), tau, tau**2 - 1/3,
                             np.sin(np.pi*tau), np.cos(np.pi*tau)))
    k = basis.shape[1]
    dim = k*m
    products = basis[:, :, None] * basis[:, None, :]
    # Penalize drift more than the intercept. Anchor the sum of the
    # intercepts at m and drift sums at zero. This removes the common
    # scale ambiguity even when a low-SNR window contributes little energy.
    ridge = np.repeat([1e-5, 2e-4, 5e-4, 5e-4, 5e-4], m)
    anchor = np.zeros(dim)
    anchor[:m] = 1.
    penalty = np.diag(ridge) + np.kron(np.eye(k), np.ones((m, m)))
    weights = good.astype(float)
    for i in range(4):
        wa = weights[...,None]*a
        inv = np.linalg.solve(a.swapaxes(-1,-2)@wa+1e-6*np.eye(5),wa.swapaxes(-1,-2))
        p = weights[...,None]*(np.eye(m)-a@inv)
        h = gram*p - (20*variance[...,None])*np.eye(m)*p
        system = np.einsum('wkl,nwij->nkilj', products, h, optimize=True)
        system = system.reshape(n, dim, dim)
        # Normalize each trial and IRLS pass separately. In original units
        # this scales both the ridge and the sum penalty by the mean diagonal.
        energy = np.trace(system, axis1=1, axis2=2) / dim
        system /= np.maximum(energy, 1.)[:, None, None]
        q = np.linalg.solve(system + penalty, (m*anchor)[None, :, None])
        scale = np.clip(basis @ q.reshape(n, k, m), .15, 6.)
        scale /= np.exp(np.log(scale).mean(2,keepdims=True))
        residual = p @ (y*scale[...,None])
        err = np.mean(residual**2,-1)
        weights = good/(scale**2+.2+err/(8*variance))
    filt = inv*scale[...,None,:]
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
    # Fit a population covariance in response coordinates with paired spatial
    # permutations, onset jitter and independent source noise.
    ref = np.concatenate([ref[:,:,[*idx,*(j+3 for j in idx)]] for idx in permutations(range(3))])
    ref = np.concatenate([ref, ref, np.roll(ref,1,1), np.roll(ref,-1,1)])
    examples = ref[:,3:14].reshape(len(ref),-1)
    mu = examples.mean(0)
    cov = 1.10*np.cov(examples.T)+.0007*np.eye(66)
    rest = np.r_[:3,14:16]
    r = z[:,rest]
    rvar = var[:,rest]
    s = np.median(r,1)
    for _ in range(3):
        # A high-power artifact can make the plug-in log variance too
        # optimistic. Limit leverage in both tails, especially for spikes.
        delta = r - s[:, None]
        tail = 4 * delta**4 + 2 * np.maximum(delta, 0.)**4
        wr = 1 / (rvar + .16*delta**2 + tail)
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
        v = v + .05*(obs-content)**2
    style = s + vs/scale[:,0] * (col.T@alpha)[...,0]
    # Enforce the stated support of the two clean physiological factors.
    style = style.clip(-1., .8)
    content = content.clip(-1.4, .9)
    clean = np.broadcast_to(style[:,None],z.shape).copy()
    clean[:,3:14] += content.reshape(len(s),11,6)*np.exp(.5*style[:,None])
    # Partial phase lead for the downstream recurrent filter.
    clean[:,1:] += .085*np.diff(clean,axis=1)
    logp = np.log(np.clip(1/(.007+var*.09),65,150))
    return np.clip(clean[:,None],-5,5), np.clip(style,-2,2),logp
