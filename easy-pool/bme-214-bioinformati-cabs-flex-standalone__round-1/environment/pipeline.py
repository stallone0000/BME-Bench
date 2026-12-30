import numpy as np
from scipy.optimize import brentq
from trajectory import Atoms, Trajectory
from cmap import ContactMapFactory
from cluster import Clustering


def fractions(weights, bias):
    """Return normalized collections, final residue and log activities."""
    remaining = weights / weights.sum()
    collections, activity = [], []
    for recovery in (.35, .48):
        for affinity in bias:
            def balance(log_a):
                return remaining @ (1 / (1 + np.exp(-log_a) / affinity)) - recovery
            log_a = brentq(balance, -40., 40., xtol=1.e-14)
            free = 1 / (1 + np.exp(log_a) * affinity)
            captured = remaining * (1 - free)
            remaining = remaining * free
            collections.append(captured / captured.sum())
            remaining /= remaining.sum()
            activity.append(log_a)
    return np.array(collections + [remaining]), np.array(activity)


def analyze(reference, confidence, coordinates, cutoff, base, bias, k):
    template = Atoms(reference)
    n = len(reference)
    f = base.size
    traj = Trajectory(template, coordinates.copy(), list(range(f)), weights=confidence)
    traj.superimpose_to(template)
    factory = ContactMapFactory('A', 'A', template)
    pairs = np.triu_indices(n, 4)
    contacts = np.stack([factory.mk_cmtx(factory.mk_dmtx(frame), cutoff)[pairs]
                         for frame in traj.coordinates.reshape(f, n, 3)])
    medoids, weights = Clustering(traj, contacts).representatives(int(k), base, bias)
    ids = np.array(medoids.headers)
    q, activity = fractions(weights, bias[:, ids])
    means, excursions, correlations = medoids.profiles(q)
    out = [ids, weights, means, excursions, correlations, q @ contacts[ids], activity]
    s = 2 * len(bias) + 1
    shapes = [(k,), (k,), (s,n,3), (s,n), (s,n,n), (s,len(pairs[0])), (s-1,)]
    if [np.shape(a) for a in out] != shapes:
        raise ValueError("invalid summary shapes")
    return np.concatenate([np.asarray(a, dtype='<f8').ravel() for a in out])
