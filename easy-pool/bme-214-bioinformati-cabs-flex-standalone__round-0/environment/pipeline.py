import numpy as np
from trajectory import Atoms, Trajectory
from cmap import ContactMapFactory
from cluster import Clustering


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
    q = bias[:, ids] * weights
    q /= q.sum(axis=1, keepdims=True)
    means, excursions, correlations = medoids.profiles(q)
    out = [ids, weights, means, excursions, correlations, q @ contacts[ids]]
    s = len(bias)
    shapes = [(k,), (k,), (s,n,3), (s,n), (s,n,n), (s,len(pairs[0]))]
    if [np.shape(a) for a in out] != shapes:
        raise ValueError("invalid summary shapes")
    return np.concatenate([np.asarray(a, dtype='<f8').ravel() for a in out])
