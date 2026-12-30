"""Draws and closed-loop acquisition. No query coordinates in worker inputs."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

TISSUE = np.loadtxt(Path(__file__).with_name('geometry.csv'), delimiter=',')
# M Q G panel warp, dropout, lane, sd, slip, recoil, mix, ambient, aperture, shear
REGIMES = {
    'strip':     (76,112,112,1.15,.10, .8,.64,.026,1.12,.22,.15,.023,.055),
    'oblique':   (88,112,120,1.42,.04, .9,.66,.027,1.25,.23,.18,.023,.062),
    'recoil':    (76,112,112,1.14,.05, .7,.65,.030,1.40,.21,.14,.023,.050),
    'crossfeed': (80,112,112,1.13,.04, .8,.62,.025,1.15,.28,.12,.023,.050),
    'dim':       (80,112,104,1.18,.04, .8,.62,.024,1.14,.20,.36,.0225,.055),
    'lane':      (84,112,112,1.17,.06,1.9,.606,.025,1.20,.21,.16,.023,.065),
}


def rotation(rng):
    c, s = np.cos(a := rng.uniform(-np.pi, np.pi)), np.sin(a)
    return np.array([[c,s],[-s,c]])


def spill(rng, n, maximum):
    p = rng.permutation(n).reshape(-1, 2)
    v = rng.uniform(.65 * maximum, maximum, len(p))
    matrix = np.eye(n)
    i, j = p.T
    matrix[i,j] = matrix[j,i] = v
    matrix[i,i] = matrix[j,j] = 1-v
    return matrix


def basis(x):
    return np.stack([np.ones_like(x), np.sin(6*x), np.cos(6*x), np.sin(12*x)], axis=-1)


def deform(z, coef):
    x = z[:,0] + basis(z[:,1]) @ coef[0]
    y = z[:,1] + basis(x) @ coef[1]
    return np.column_stack([x,y])


def gate(y, aim, width):
    return .15 + .85*np.exp(-.5*np.sum((y-aim)**2, axis=1)/width**2)


class Experiment:
    def __init__(self, seed, name, rep):
        m,q,g,stretch,gap,lane_sd,sd,slip,recoil,mix,bg,width,drive = REGIMES[name]
        rng = np.random.default_rng([seed, list(REGIMES).index(name), rep])
        n = m+q
        rows = TISSUE[rng.choice(len(TISSUE), n, replace=False)]
        z = rows[:, :2].copy()
        z += rng.uniform(.015,.04)*np.sin(z[:, ::-1]*rng.uniform(6,12)+rng.uniform(-3,3,2))
        z = z * rng.uniform(.80,.89,2) @ rotation(rng) + rng.uniform(-.04,.04,2)
        z += rng.normal(0,.002,z.shape)
        signed = (z @ rotation(rng))[:,0] - rng.uniform(-.12,.12)
        w = np.where(abs(signed)<gap/2, .04, 1.)
        anchors = rng.choice(n, m, replace=False, p=w/w.sum())
        order = np.r_[anchors, rng.permutation(np.setdiff1d(np.arange(n), anchors))]
        z = z[order]
        kind = rows[order,2].astype(np.int64)
        lane = rng.integers(0, 8, n)
        if name == 'lane':
            lane[m::6] += 8
        scales = np.array([rng.uniform(.18,.22),rng.uniform(.070,.082)])
        warp = rotation(rng) @ np.diag([stretch,1/stretch])
        amp = np.array([.92,.73,rng.uniform(1.,1.7),lane_sd])
        noise = sd * rng.uniform(.8,1.2,n)
        d2 = cdist(z @ warp, z @ warp, 'sqeuclidean')
        K = sum(a*a*np.exp(-.5*d2/l**2) for l,a in zip(scales,amp))
        K += amp[2]**2 * (kind[:,None]==kind) + amp[3]**2 * (lane[:,None]==lane)
        K[np.diag_indices(n)] += noise**2
        molecular_mix = spill(rng,n,mix+.045)
        x = molecular_mix @ (np.linalg.cholesky(K) @ rng.standard_normal((n,g)))
        read = rng.uniform(.10,.20,n)
        x += read[:,None] * rng.standard_normal(x.shape)
        self.data = dict(x=x, kind=kind, lane=lane, scales=scales, warp=warp, noise=noise,
                         amp=amp, anchor=z[:m].copy(), seed=np.array(rng.integers(2**31)),
                         mix=molecular_mix, read=read, focus=np.array(width))
        r = z[m:].copy()
        self.truth = [r]
        self.params = []
        self.avidity = np.exp(rng.normal(0,.28,q))
        self.rngs = []
        u = rng.normal(0,slip,r.shape)
        for j, raw in enumerate((r+u, r-recoil*u)):
            coef = drive*rng.uniform(-1,1,(2,4))
            probes = np.linspace(-.6,.6,24)
            scan = basis(probes) @ coef.T + rng.normal(0,.016,(24,2))
            self.truth.append(deform(raw,coef))
            eff = np.clip(rng.lognormal(0,.32,q),.48,2.)
            cal = dict(efficiency=eff, radius=(.134,.086)[j], rate=(150.,520.)[j], bins=(64,96)[j],
                       ambient=bg, scan=scan, slip=slip, recoil=recoil, mix=spill(rng,q,mix))
            self.params.append({k:np.asarray(v) for k,v in cal.items()})
            self.rngs.append(int(rng.integers(2**62)))
        assert np.max(np.abs(self.truth)) < 1 and np.max(abs(z)) < 1

    def capture(self, j, aims):
        c = self.params[j]
        r,b,h = self.truth
        first = gate(r,aims[0],self.data['focus'])
        light = first if j == 0 else (1-.45*first)*gate(b,aims[1],self.data['focus']*.8)
        eff = c['efficiency']*light*self.avidity
        y = self.truth[j+1]
        signal = c['rate']*np.outer(eff,eff)*np.exp(-.5*cdist(y,y,'sqeuclidean')/c['radius']**2)
        np.fill_diagonal(signal,0.)
        mean = c['ambient'] + c['mix'] @ signal @ c['mix'].T
        bins = int(c['bins'])
        counts = np.triu(np.random.default_rng(self.rngs[j]).binomial(bins,-np.expm1(-mean/bins)),1)
        return dict(c, count=counts+counts.T)
