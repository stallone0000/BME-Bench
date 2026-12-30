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
def _length_probability(distance, decay, observed):
    """Single observed length conditional on its source and assay offset."""
    normalizer = 1 + 2 * decay + 2 * decay**2
    stutter = np.where(distance == 0, 1,
                       np.where(distance == 1, decay,
                                np.where(distance == 2, decay**2, 0)))
    return 0.99 * stutter / normalizer + (0.01 / 64) * (
        (observed >= 1) & (observed <= 64))


def measure(panel, means, distances, best):
    """Integrate assay noise, retaining shared bias and offspring transmission."""
    observed = panel.calls // panel.unit[:, None, None, None]
    single = _length_probability(
        distances, panel.decay[:, :, None, None, None, :, None, None],
        observed[:, :, None, None, None, :, None, :])
    same = observed[..., 0] == observed[..., 1]
    sorting = np.where(same, 1., 2.)[:, :, None, None, None, :]
    assignment = single[..., 0, 0] * single[..., 1, 1]
    assignment += (single[..., 0, 1] * single[..., 1, 0]) * (
        ~same[:, :, None, None, None, :])
    single_source = 0.5 * sorting * (
        single[..., 0, 0] * single[..., 0, 1]
        + single[..., 1, 0] * single[..., 1, 1])
    dropout = panel.dropout[:, :, None, None, None, :]
    assay = (1 - dropout) * assignment + dropout * single_source
    orthogonal = np.where(observed[:, :, None, None, 1, 0] != 0,
                          assay[:, :, :, :, 1, 1], 1.)
    diploid = assay[..., 0] * orthogonal[..., None]

    probe = panel.probe // panel.unit[:, None]
    matches = (means[:, None] == probe[:, :, None, None, None]).sum(axis=-1)
    support_probability = 0.025 + 0.4375 * matches
    spanning = (support_probability ** panel.support[:, :, None, None]
                * (1 - support_probability) ** (panel.reads - panel.support)[:, :, None, None])

    desc = panel.desc // panel.unit[:, None]
    length = desc[:, :, None, None, None]
    offspring = np.where(length > 0,
                         _length_probability(np.abs(means[:, None] - length), 0.04, length), 1.)
    link = np.stack((panel.link, 1 - panel.link), axis=-1)
    offspring *= link[:, :, None, None, :]

    sizes = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06])
    paternal = panel.risk * panel.father
    maternal = panel.risk * (1 - panel.father)
    prior = np.column_stack((1 - panel.risk, paternal[:, None] * sizes, maternal[:, None] * sizes))
    weighted = (diploid[..., None] * (spanning[..., None, None] * offspring[..., None, :])
                * prior[:, None, None, :, None, None])
    # Arrange small likelihood tables by bias, child, and (relay bit, allele pair).
    weighted = np.ascontiguousarray(weighted.transpose(0, 4, 1, 5, 2, 3)).reshape(
        len(panel.pos), 3, panel.alt.shape[1], 8, 13)
    total = weighted.sum(axis=-1)
    scale = total.max(axis=(1, 3), keepdims=True)
    total /= scale
    weighted /= scale[..., None]
    return total, weighted
