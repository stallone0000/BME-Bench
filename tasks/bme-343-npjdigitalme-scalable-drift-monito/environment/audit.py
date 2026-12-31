"""Fixed commissioning endpoints. No dependence on the live study labels."""
import numpy as np
import pandas as pd
from drift.categorical import HellingerDriftCalculatorJackKnife, hellinger_distance
from drift.numeric import EMDDriftCalculatorJackKnife_1D
from drift.stats import standardize, w_avg


def ranks(atlas, labels):
    # A positive and a negative are independent draws from the panel.
    k, m, _ = atlas.shape
    matrices = []
    for j, s in enumerate(atlas[:, :, -3:].transpose(2, 0, 1)):
        num = np.zeros((k, k))
        for b in range(k):
            neg = np.sort(s[b, labels[b, :, j] == 0])
            wins = (np.searchsorted(neg, s, 'left') + np.searchsorted(neg, s, 'right')) * .5
            num[:, b] = (wins * labels[:, :, j]).sum(1) / m**2
        matrices.append(num)
    return np.array(matrices), labels.mean(1)


def performance(p, rank):
    num, prevalence = rank
    r = p @ prevalence
    return np.stack([((p @ a) * p).sum(-1) for a in num], -1) / (r * (1-r))


def calibrate(ref):
    rng = np.random.default_rng(709)
    cols = [HellingerDriftCalculatorJackKnife() if j < 2 else EMDDriftCalculatorJackKnife_1D()
            for j in range(ref.shape[1])]
    records = []
    for w in np.array_split(np.arange(len(ref)), 48):
        pool = np.setdiff1d(np.arange(len(ref)), w)
        repeats = []
        for _ in range(6):
            u, v = (rng.choice(pool, len(w), replace=False) for _ in range(2))
            repeats.append([calc.predict((x[u], x[v], x[w])) for x, calc in zip(ref.T, cols)])
        records.append(np.mean(repeats, axis=0))
    return pd.DataFrame(records).agg(['mean', 'std'])


def drift(p, atlas, stats):
    k, m, _ = atlas.shape
    values = []
    for j, x in enumerate(atlas.transpose(2, 0, 1)):
        if j < 2:
            hist = np.eye(3)[x.astype(int)].mean(1)
            values.append([hellinger_distance(hist[0], row) for row in p @ hist])
        else:
            order = np.argsort(x.ravel())
            dx = np.diff(x.ravel()[order])
            cdf = np.eye(k)[order // m].cumsum(0)[:-1] / m
            # Integrate absolute difference of empirical CDFs.
            values.append(np.abs(p @ (cdf - cdf[:, :1]).T) @ dx)
    frame = standardize(pd.DataFrame(np.array(values).T), std_stats=stats)
    return w_avg(frame, pd.Series([1/4]*4 + [1/5]*5 + [1/3]*3)).to_numpy()
