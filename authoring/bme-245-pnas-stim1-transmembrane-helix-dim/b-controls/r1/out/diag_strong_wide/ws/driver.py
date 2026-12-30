"""Frozen integration path for one batch of independent windows."""
import sys
import numpy as np
from core.trainset import TrainSet
from core.rcmodel import Surface, RCModel
from core.selector import Planner, RCModelSelector


def run(cv, exposure, counts, ids, ends):
    n, m = exposure.shape
    x = np.column_stack([np.arange(n*m), cv.reshape(n*m, 77)])
    data = TrainSet(2, x[ids], ends)
    model = Surface(states=('free', 'bound'))
    mass = np.array(model.train_hook(data, cv, exposure, counts), dtype=float, copy=True)
    interior = x[m:-m]
    p = RCModel.__call__(model, interior)
    shape = (n-2, m)
    if mass.shape != shape or p.shape != (len(interior), 1):
        raise ValueError('surface shape')
    sel = Planner(model)
    bias = RCModelSelector._biases(sel, interior)
    factor = np.asarray(sel.correction(interior, mass.copy(), bias.copy()), float)
    if factor.shape != (len(interior),):
        raise ValueError('correction shape')
    if not np.isfinite(factor).all() or np.any(factor<=0):
        raise ValueError("nonpositive correction")
    proposal = factor*bias
    return np.stack((p.reshape(shape), mass, proposal.reshape(shape)/proposal.sum()))


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as batch:
        result = np.stack([run(*args) for args in zip(*(batch[k] for k in
                           ('cv', 'exposure', 'counts', 'ids', 'ends')))])
    np.save(sys.argv[2], result, allow_pickle=False)
