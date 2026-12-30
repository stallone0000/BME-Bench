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

_DELTA = np.array([0, -4, -2, -1, 1, 2, 4, -4, -2, -1, 1, 2, 4], dtype=np.int16)


def _single_prob_from_dist(abs_dist, q):
    # abs_dist: integer array >= 0, q: broadcastable float array
    q2 = q * q
    denom = 1.0 + 2.0 * q + 2.0 * q2
    geom = np.where(
        abs_dist == 0,
        1.0 / denom,
        np.where(abs_dist == 1, q / denom, np.where(abs_dist == 2, q2 / denom, 0.0)),
    )
    return 0.99 * geom + (0.01 / 64.0)


def measure(panel, means, distances, best):
    """Exact single-child diploid, spanning, and offspring-length log-likelihoods."""
    T, N = panel.valid.shape
    # distances: (T, N, 4, 13, 3, 2, 2, 2) -> (t, j, pair, ev, bias, assay, exp_side, obs_idx)
    q = panel.decay[:, :, None, None, None, :]  # (T, N, 1, 1, 1, 2)
    p_single = _single_prob_from_dist(distances, q[:, :, :, :, :, :, None, None])

    # Exact sorted pair likelihood given source (y0, y1) vs dropout (y0, y0) or (y1, y1)
    # calls: (T, N, 2, 2)
    same_obs = (panel.calls[:, :, :, 0] == panel.calls[:, :, :, 1])[:, :, None, None, None, :]
    orth_avail = (panel.calls[:, :, 1, 0] > 0)  # (T, N)

    # No-dropout likelihood
    p00 = p_single[..., 0, 0]
    p01 = p_single[..., 0, 1]
    p10 = p_single[..., 1, 0]
    p11 = p_single[..., 1, 1]
    lik_nodrop = np.where(same_obs, p00 * p11, p00 * p11 + p01 * p10)

    # Dropout likelihood: uniform over (y0,y0) or (y1,y1)
    lik_d0 = np.where(same_obs, p00 * p01, 2.0 * p00 * p01)
    lik_d1 = np.where(same_obs, p10 * p11, 2.0 * p10 * p11)
    lik_drop = 0.5 * (lik_d0 + lik_d1)

    dr = panel.dropout[:, :, None, None, None, :]
    lik_assay = (1.0 - dr) * lik_nodrop + dr * lik_drop

    # Mask missing orthogonal assay to likelihood 1.0
    lik_assay[:, :, :, :, :, 1] = np.where(
        orth_avail[:, :, None, None, None], lik_assay[:, :, :, :, :, 1], 1.0
    )

    ll_diploid = np.log(np.maximum(lik_assay[..., 0], 1e-300)) + np.log(
        np.maximum(lik_assay[..., 1], 1e-300)
    )  # (T, N, 4, 13, 3)

    # Exact spanning reads likelihood (independent of bias)
    probe_c = (panel.probe // panel.unit[:, None])[:, :, None, None]  # (T, N, 1, 1)
    m0 = (means[:, None, :, :, 0] == probe_c).astype(np.int32)
    m1 = (means[:, None, :, :, 1] == probe_c).astype(np.int32)
    p_sup = 0.025 + 0.875 * 0.5 * (m0 + m1)  # (T, N, 4, 13)
    k_sup = panel.support[:, :, None, None]
    n_rd = panel.reads[:, :, None, None]
    ll_span = k_sup * np.log(p_sup) + (n_rd - k_sup) * np.log(1.0 - p_sup)
    ll_span = np.where(n_rd > 0, ll_span, 0.0)

    ll_child = ll_diploid + ll_span[:, :, :, :, None]  # (T, N, 4, 13, 3)

    # Exact offspring length desc likelihood conditioned on transmitted side r in {0, 1}
    # Shape: (T, 2_tracked, 2_side_r, 4_pair, 13_ev)
    ll_desc = np.zeros((T, 2, 2, 4, 13), dtype=np.float64)
    q_off = 0.04
    for k in range(2):
        c_idx = int(panel.tracked[k])
        avail = panel.desc[:, c_idx] > 0
        if not np.any(avail):
            continue
        obs_c = (panel.desc[:, c_idx] // panel.unit)[:, None, None]  # (T, 1, 1)
        rec = panel.recur[:, None, None]  # (T, 1, 1)
        for r in range(2):
            y_r = means[:, :, :, r]  # (T, 4, 13)
            p_base = _single_prob_from_dist(np.abs(y_r - obs_c), q_off)
            # Check which events changed side r
            lik = p_base.copy()
            ev_slice = slice(1, 7) if r == 0 else slice(7, 13)
            signs = np.where(_DELTA[ev_slice] < 0, -1, 1)[None, None, :]
            y_chg = y_r[:, :, ev_slice]
            p0 = p_base[:, :, ev_slice]
            p_same = _single_prob_from_dist(np.abs((y_chg + signs) - obs_c), q_off)
            p_opp = _single_prob_from_dist(np.abs((y_chg - signs) - obs_c), q_off)
            lik[:, :, ev_slice] = (1.0 - rec) * p0 + rec * (0.82 * p_same + 0.18 * p_opp)
            ll_desc[:, k, r] = np.where(avail[:, None, None], np.log(np.maximum(lik, 1e-300)), 0.0)

    return {"ll_child": ll_child, "ll_desc": ll_desc}
