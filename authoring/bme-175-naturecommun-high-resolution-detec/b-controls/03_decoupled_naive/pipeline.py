import numpy as np
import preprocessing as pre
import postprocessing as post


def call(data):
    n, m = data['A'].shape
    qc = {k: data[k].copy() for k in ('sigma', 'precision', 'error', 'group')}
    states = post.STATES.copy()
    ll = pre.evidence(pre.prep_input_table(data), qc, states.copy())
    if not (type(ll) is np.ndarray and ll.shape == (n, m, len(states), 3)
            and ll.dtype == np.float64 and np.isfinite(ll).all()):
        raise ValueError("invalid log evidence")
    out = post.infer_ploidy(ll, data['group'].copy())
    if not (type(out) is np.ndarray and out.shape == (n, m) and out.dtype.kind in 'iu'
            and out.min() >= 0 and out.max() < len(states)):
        raise ValueError("invalid call matrix")
    return post.merge_adjacent_bins(out)
