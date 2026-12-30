import numpy as np
from scipy.optimize import brentq
from trajectory import Atoms, Trajectory
from cmap import ContactMapFactory
from cluster import Clustering


def capture(feed, affinity, recovery):
    def balance(log_a):
        return np.sum(feed / (1 + np.exp(-log_a) / affinity)) - recovery
    log_a = brentq(balance, -40., 40., xtol=1.e-14)
    free = feed / (1 + np.exp(log_a) * affinity)
    taken = feed / (1 + np.exp(-log_a) / affinity)
    return taken / taken.sum(), free / free.sum(), log_a


def fractions(weights, bias, contacts=None):
    """With contacts, resolve the pulse and chase. Without, run an untreated control."""
    p = weights / weights.sum()
    rows, activity, yields = [], [], []
    if contacts is None:
        feed = p
    else:
        n = (7 + np.sqrt(1 + 8 * contacts.shape[1])) / 2
        counts = contacts.sum(1)
        changes = counts[:,None] + counts - 2 * (contacts @ contacts.T)
        conductance = np.exp(-changes / (.65*n))
        protection = np.exp(-counts / n)
        feed = np.array([p, np.zeros_like(p)])
    for recovery, dwell in ((.35, .45), (.48, .90)):
        for s, affinity in enumerate(bias):
            if contacts is not None:
                probe = bias[(s+1) % len(bias)]
                rate = .8 * protection * probe / (1 + probe)
                labeled = feed[0] * (-np.expm1(-rate))
                feed[0] -= labeled
                feed[1] += labeled
                affinity = np.stack([affinity, 3. * np.sqrt(affinity)])
            bound, feed, a = capture(feed, affinity, recovery)
            activity.append(a)
            if contacts is None:
                rows.append(bound)
                continue
            totals = bound.sum(1)
            rows.extend(bound / totals[:,None])
            yields.append(totals[1])
            jump = dwell * conductance * p
            feed = feed * (1 - jump.sum(1)) + feed @ jump
    if contacts is None:
        return np.array(rows + [feed]), np.array(activity)
    totals = feed.sum(1)
    rows.extend(feed / totals[:,None])
    yields.append(totals[1])
    return np.array(rows), np.array(activity), np.array(yields)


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
    q, activity, tagged = fractions(weights, bias[:, ids], contacts[ids])
    means, excursions, correlations = medoids.profiles(q)
    out = [ids, weights, means, excursions, correlations, q @ contacts[ids], activity, tagged]
    b = 2 * len(bias) + 1
    s = 2*b
    shapes = [(k,), (k,), (s,n,3), (s,n), (s,n,n), (s,len(pairs[0])), (b-1,), (b,)]
    if [np.shape(a) for a in out] != shapes:
        raise ValueError("invalid summary shapes")
    return np.concatenate([np.asarray(a, dtype='<f8').ravel() for a in out])
