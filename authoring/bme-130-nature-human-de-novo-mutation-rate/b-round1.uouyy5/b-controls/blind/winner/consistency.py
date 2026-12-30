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
def _length_probability(distance, decay, in_uniform_range):
    """Probability of one observed length at the given absolute residual."""
    normalizer = 1 + 2 * decay + 2 * decay**2
    local = decay ** np.minimum(distance, 2)
    local *= distance <= 2
    return (0.99 / normalizer) * local + (0.01 / 64) * in_uniform_range


def measure(panel, means, distances, best):
    """Compute likelihoods and event probabilities by listed pair and bias."""
    # The individual residuals retain both orderings and the same-source
    # assignments needed for dropout.
    copies = panel.calls // panel.unit[:, None, None, None]
    observed = copies[:, :, None, None, None, :, None, :]
    decay = panel.decay[:, :, None, None, None, :, None, None]
    p = _length_probability(distances, decay, (observed >= 1) & (observed <= 64))
    keep_both = p[..., 0, 0] * p[..., 1, 1] + p[..., 0, 1] * p[..., 1, 0]
    one_source = p[..., 0, 0] * p[..., 0, 1] + p[..., 1, 0] * p[..., 1, 1]
    dropout = panel.dropout[:, :, None, None, None, :]
    assay = (1 - dropout) * keep_both + dropout * one_source
    equal = copies[..., 0] == copies[..., 1]
    assay *= np.where(equal, 0.5, 1)[:, :, None, None, None, :]
    available = np.any(copies != 0, axis=-1)
    assay = np.where(available[:, :, None, None, None, :], assay, 1)

    descendant = panel.desc // panel.unit[:, None]
    observed_desc = descendant[:, :, None, None, None]
    p_desc = _length_probability(
        np.abs(means[:, None] - observed_desc),
        0.04,
        (observed_desc >= 1) & (observed_desc <= 64),
    )
    link = panel.link[:, :, None, None]
    offspring = link * p_desc[..., 0] + (1 - link) * p_desc[..., 1]
    offspring = np.where(descendant[:, :, None, None] != 0, offspring, 1)

    steps = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06])
    prior = np.empty((len(panel.unit), 13))
    prior[:, 0] = 1 - panel.risk
    prior[:, 1:7] = (panel.risk * panel.father)[:, None] * steps
    prior[:, 7:] = (panel.risk * (1 - panel.father))[:, None] * steps

    joint = assay.prod(axis=-1) * offspring[..., None] * prior[:, None, None, :, None]
    joint = joint.swapaxes(-1, -2)
    likelihood = joint.sum(axis=-1)
    classes = np.divide(
        joint, likelihood[..., None], out=np.zeros_like(joint),
        where=likelihood[..., None] > 0,
    )
    return likelihood, classes
