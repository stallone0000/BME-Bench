"""Private, synthetic paired processing audit at the cached feature boundary."""
import numpy as np
from scipy.optimize import brentq

# panel version share, history & validation route logits, severity loading,
# dropout, coordinate loss, QC/patient faults, burst, noise, distortion, hazard slope
REGIMES = {
    "migration": (.48, -1.3, 1.6, .5, .20, .09, .045, .045, .04, .10, .50, .94),
    "referral":  (.35, 1.1, -1.4, 1.5, .32, .11, .04, .04, .02, .095, .56, .96),
    "archive":   (.59, -.6, .8, .9, .16, .08, .10, .025, .02, .10, .52, .83),
    "bursts":    (.47, .7, -.9, .6, .19, .07, .02, .077, .21, .092, .49, .97),
    "coverage":  (.55, -1., .5, 1.1, .38, .19, .05, .05, .04, .10, .48, .88),
    "rebuild":   (.41, 1.3, -.8, .8, .22, .12, .06, .05, .05, .135, .68, 1.18),
}
AXES = ('preserve','repair','order','survival','withdrawal')
POOLED = np.array([.12,.16,.2,.03,.06])
LIMIT = np.array([.15,.2,.25,.04,.08])


def draw(name, seed, net):
    q, old, new, conf, absent, loss, qc, gross, burst, noise, mix, slope = REGIMES[name]
    rng = np.random.default_rng(seed)
    n = 3072
    normal = rng.standard_normal
    def binary(logit):
        return rng.random(logit.shape) < 1 / (1 + np.exp(-logit))

    f = normal((n,9))
    for group, shift in [(slice(512,1536), .35), (slice(1536,None), -.32)]:
        rotation = np.eye(9) + normal((9,9))*.075
        f[group] = f[group] @ rotation
        f[group,0] += shift
    version = binary(np.repeat([0.,old,new],[512,1024,1536]) + conf*f[:,0])
    version[:512] = rng.random(512) < q
    # Shared technical variation and stream-specific responses to export version.
    technical = normal((n,2))
    technical[512:] *= np.where(version[512:,None], 1.32, .85)
    central, local = np.empty((2,n,3,16))
    fault = np.zeros_like(central, bool)
    for m in range(3):
        L = normal((5,16))
        L[0] = .35 + .75*np.abs(L[0])
        L /= np.linalg.norm(L, axis=0)
        z = f[:, [0,1,2,3+2*m,4+2*m]] @ L + .055*normal((n,16))
        central[:,m] = z
        base = .65*normal(16)
        diff = .46*normal(16)
        u = normal((2,16))*.24
        y = local[:,m]
        for k in range(2):
            group = version == k
            transform = np.eye(16) + mix*normal((16,16))/4.
            y[group] = z[group] @ transform + base + (2*k-1)*diff
        y += technical @ u + noise*(.83 + .17*m)*normal((n,16))
        p = np.repeat([qc,gross*.83,gross*1.17],[512,1024,1536])
        bad = rng.random((n,16)) < p[:,None]*(.8+.2*m)
        for row in np.flatnonzero(rng.random(n-512) < burst) + 512:
            bad[row,rng.choice(16,3,replace=False)] = True
        y[bad] += rng.choice([-1.,1.],bad.sum())*rng.uniform(1.2,4.9,bad.sum())
        fault[:,m] = bad
        # Referral and severity affect support even within a processing version.
        miss = binary(np.log(loss/(1-loss)) + .25*f[:,0,None] + .25*normal((n,16)))
        for row in np.flatnonzero(miss.sum(1)>9):
            miss[row,rng.choice(16,7,replace=False)] = False
        if m:
            miss[binary(np.log(absent/(1-absent)) + .75*f[:,0] +
                        .6*(version-.5) + .35*(m-1))] = True
        miss[:512] = False
        central[:,m][miss] = local[:,m][miss] = np.nan
    score = net.scores(central[512:1536])
    death = (rng.exponential(size=1024)/(.012*np.exp(slope*score)))**(1/1.12)
    censor = np.minimum(72., rng.exponential(65.,1024))
    labels = np.column_stack((death <= censor, np.ceil(np.minimum(death,censor))))
    assert np.any((labels[:,0]==1) & (labels[:,1]<=12))
    return central[:512], local[:512], local[512:], central[512:], fault[512:], labels, score


def reference(score, labels):
    event, month = labels.T
    t = month.astype(int)
    deaths = np.bincount(t, event, minlength=73)
    def risk(w):
        return np.bincount(t,w,minlength=73)[::-1].cumsum()[::-1]
    def derivative(b):
        w = np.exp(b*score)
        return deaths @ (risk(score*w)/np.maximum(risk(w),1e-100)) - event@score
    b = (.25 if derivative(.25)>=0 else 2. if derivative(2.)<=0
         else brentq(derivative,.25,2.))
    H = np.cumsum(deaths / np.maximum(risk(np.exp(b*score)),1e-100))
    return b, H[[12,36,60]]


def metrics(net, z, y, fault, labels, r, s, b, h):
    B, H = reference(r,labels)
    error = abs(z-y)
    ordinary = np.nanmean(error[~fault])
    repair = np.nanmean(error[fault])
    event, t = labels.T
    pair = (event[:,None]>0) & (t[:,None]<t)
    def sign(a):
        return np.sign(a[:,None]-a)[pair]
    order = np.mean(((sign(s)-sign(r))/2)**2)
    z, y = z[1024:], y[1024:]
    have = np.isfinite(z).any(2)
    def replay(x):
        inputs = [x]
        for m in range(3):
            dropped = x.copy()
            dropped[:,m] = np.nan
            inputs.append(dropped)
        return net.scores(np.concatenate(inputs)).reshape(4,-1)
    R, S = replay(z), replay(y)
    delta = np.exp(-h*np.exp(b*S[0,:,None])) - np.exp(-H*np.exp(B*R[0,:,None]))
    survival = np.mean(abs(delta)+np.maximum(delta*[1,0,-1],0))
    change = abs(b*(S[0]-S[1:]) - B*(R[0]-R[1:]))
    withdrawal = np.mean([v[have[:,m] & (have.sum(1)>1)].mean() for m,v in enumerate(change)])
    return np.array([ordinary,repair,order,survival,withdrawal])
