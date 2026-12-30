from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

SOURCE = np.loadtxt(Path(__file__).with_name('geometry.csv'), delimiter=',')
# landmarks, queries, genes, short scale, anisotropy, noise, marker, lane, void, dose1, dose2
REGIMES = {
    'laminar': (178, 200, 96, .064, 1.1, .76, 1.3, .58, .00, 1.25, 3.2),
    'seam': (182, 190, 112, .061, 1.23, .77, 1.2, .5, .10, 1.5, 3.8),
    'oblique': (195, 190, 96, .074, 1.9, .82, 1.3, .42, .04, 1.5, 3.1),
    'thin_panel': (205, 212, 64, .079, 1.16, .81, 1.1, .74, .02, 1.8, 3.7),
    'low_capture': (205, 218, 128, .067, 1.05, .73, 1.1, .62, .03, .55, 1.6),
    'deep_void': (145, 224, 128, .074, 1.21, .72, 1.42, .64, .14, 1.8, 4.5),
    'strong_markers': (180, 208, 112, .06, 1.29, .83, 2.5, .39, .05, 1.3, 3.4),
    'lane_shift': (174, 205, 112, .073, 1.2, .84, 1.1, 1.65, .055, 1.7, 4.2),
    'fine_domains': (227, 192, 128, .044, 1.18, .74, 1.47, .68, .03, 1.45, 3.3),
    'dilution': (221, 228, 128, .07, 1.17, 1.04, 1.22, .6, .02, 1.8, 4.6),
    'sparse': (116, 243, 128, .082, 1.3, .81, 1.5, .6, .03, 1.65, 3.7),
    'compound': (176, 224, 96, .065, 1.48, .88, 1.8, .96, .085, 1.35, 4.2)
}

def rotation(rng):
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])

def phantom(seed, family, rep):
    m, q, g, short, stretch, sd, marker, lane_sd, gap, dose1, dose2 = REGIMES[family]
    rng = np.random.default_rng([seed, list(REGIMES).index(family), rep])
    n = m + q
    rows = SOURCE[rng.choice(len(SOURCE), n, replace=False)]
    z = rows[:, :2].copy()
    z += rng.uniform(.015,.046) * np.sin(z[:, ::-1]*rng.uniform(6,12) + rng.uniform(-3,3,2))
    z = (z * rng.uniform(.76,.94,2)) @ rotation(rng) + rng.uniform(-.05,.05,2)
    z += rng.normal(0,.002,z.shape)
    signed = (z @ rotation(rng))[:,0] - rng.uniform(-.12,.12)
    weights = np.where(abs(signed)<gap/2, .04, 1.)
    anchors = rng.choice(n, m, replace=False, p=weights/weights.sum())
    order = np.r_[anchors, rng.permutation(np.setdiff1d(np.arange(n), anchors))]
    z = z[order]
    kind = rows[order,2].astype(np.int64)
    lane = rng.integers(0, 8, n)
    scales = np.array([rng.uniform(.16,.245),short])
    warp = rotation(rng) @ np.diag([stretch,1/stretch])
    amp = np.array([rng.uniform(.68,.9),rng.uniform(.58,.8),marker,lane_sd])
    noise = sd * rng.uniform(.77,1.24,n)
    d2 = cdist(z @ warp, z @ warp, 'sqeuclidean')
    K = sum(a*a*np.exp(-.5*d2/l**2) for l,a in zip(scales,amp))
    K += amp[2]**2 * (kind[:,None]==kind) + amp[3]**2 * (lane[:,None]==lane)
    K[np.diag_indices(n)] += noise**2
    x = np.linalg.cholesky(K) @ rng.standard_normal((n,g))
    info = dict(x=x, kind=kind, lane=lane, scales=scales, warp=warp, noise=noise,
                amp=amp, anchor=z[:m].copy(), seed=np.array(rng.integers(2**31)))
    truth = z[m:].copy()
    d2 = cdist(truth,truth,'sqeuclidean')
    captures = []
    for rate,radius in [(dose1,rng.uniform(.111,.143)),(dose2,rng.uniform(.043,.064))]:
        efficiency = np.clip(rng.lognormal(-.1,.48,q),.24,2.3)
        ambient = rng.uniform(.012,.063)
        mean = rate*np.outer(efficiency,efficiency)*np.exp(-.5*d2/radius**2)+ambient
        count = np.triu(rng.poisson(mean),1)
        captures.append(dict(count=count+count.T, efficiency=efficiency, rate=np.array(rate),
                             radius=np.array(radius), ambient=np.array(ambient)))
    return info, captures, truth
