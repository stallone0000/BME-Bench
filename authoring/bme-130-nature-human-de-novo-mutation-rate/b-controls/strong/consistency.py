import numpy as np


def eval_assignment(expected, observed):
    """Pure repeat lengths in copies. Preserve both diploid assignments."""
    def get_dist(seq1, seq2):
        return abs(seq1 - seq2)

    dist_00 = get_dist(expected[0], observed[0])
    dist_11 = get_dist(expected[1], observed[1])
    dist_curr = dist_00 + dist_11

    dist_01 = get_dist(expected[0], observed[1])
    dist_10 = get_dist(expected[1], observed[0])
    dist_swap = dist_01 + dist_10
    return np.stack((dist_00, dist_01, dist_10, dist_11), axis=-1).reshape(
        dist_curr.shape + (2, 2)), np.minimum(dist_curr, dist_swap)


def residuals(raw):
    """All parental index pairs, independent of grandparental orientation."""
    delta = np.array([-4,-2,-1,1,2,4])
    steps = np.zeros((13,2), dtype=int)
    steps[1:7,0] = steps[7:,1] = delta
    copies = raw.parents // raw.unit[:,None,None]
    pair = np.stack([copies[:,[0,1],[i,j]] for i in range(2) for j in range(2)], 1)
    means = pair[:,:,None,:] + steps
    bias = np.array([[-1,0],[0,0],[1,0]])
    expected = (
        means[:,None,:,:,None,None,:] + bias[None,None,None,None,:,:,None])
    observed = (raw.calls // raw.unit[:,None,None,None])[:,:,None,None,None,:,:]
    distances, best = eval_assignment(expected.transpose(6,0,1,2,3,4,5).astype(np.int16),
                                      observed.transpose(6,0,1,2,3,4,5).astype(np.int16))
    return means, distances, best


# EDIT BELOW
def _allele_prob(r, q):
    """Per-allele error law in copies with a 1% uniform component."""
    z = 1 + 2 * q + 2 * q * q
    w = np.where(r == 0, 1.0, np.where(r == 1, q, np.where(r == 2, q * q, 0.0)))
    return 0.01 / 64 + 0.99 * w / z


def measure(panel, means, distances, best):
    """Per-child diploid likelihood of every (pair, class) hypothesis.

    Competent but myopic: shared primary offset marginalised per child, spanning
    reads included, no sibling coupling of offset/orientation/clone."""
    T, N = panel.valid.shape
    d = distances.astype(float)
    L = np.ones((T, N, 4, 13))
    for a in range(2):
        q = panel.decay[:, :, a][:, :, None, None, None, None, None]
        p = _allele_prob(d[:, :, :, :, :, a], q)          # T,N,4,13,3,side,obs
        drop = panel.dropout[:, :, a][:, :, None, None, None]
        c = panel.calls[:, :, a, :]
        eq = (c[..., 0] == c[..., 1])[:, :, None, None, None]
        nod = (p[..., 0, 0] * p[..., 1, 1] + p[..., 0, 1] * p[..., 1, 0]) / np.where(eq, 2, 1)
        dro = 0.5 * (p[..., 0, 0] * p[..., 0, 1] + p[..., 1, 0] * p[..., 1, 1]) * np.where(eq, 1, 2)
        lik = (1 - drop) * nod + drop * dro                 # T,N,4,13,3
        if a == 0:
            s = panel.slip[:, None, None, None, None]
            pb = np.concatenate([s / 2, 1 - s, s / 2], -1)
            L *= (lik * pb).sum(-1)
        else:
            have = (c[..., 0] > 0)[:, :, None, None]
            L *= np.where(have, lik[..., 1], 1.0)
    lens = means * panel.unit[:, None, None, None]          # T,4,13,2 bp
    m = (lens[:, None] == panel.probe[:, :, None, None, None]).sum(-1) / 2.0
    ps = 0.025 + 0.875 * m
    k = panel.support[:, :, None, None]
    n = panel.reads[:, :, None, None]
    L *= ps ** k * (1 - ps) ** (n - k)
    return {"lik": L}
