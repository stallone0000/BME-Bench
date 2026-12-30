# Modified calibration objective for the review pipeline.
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def search_weights(val_preds, labels):
    # Strictly convex fit with a simplex constraint
    selected = val_preds[:,np.arange(len(labels)), labels]
    def evaluate(w):
        p = w@selected
        return (-np.log(p).mean() + .06*w@w,
                .12*w - (selected/p).mean(1))
    res = minimize(evaluate,np.ones(5)/5,jac=True,method='SLSQP',
                   constraints={'type':'eq','fun':lambda x:x.sum()-1,
                                'jac':lambda x:np.ones(5)},
                   bounds=[(0.,1.)]*5,tol=1e-14)
    w = res.x.clip(min=0)
    return w/w.sum()


def features(probability, attribution, mass):
    risk = probability[:,[1,2,4]].sum(1)
    ix = risk.argsort(kind='stable')
    thresholds = risk[ix[np.searchsorted(mass[ix].cumsum(),np.arange(1,6)/6)]]
    sd = np.sqrt(mass @ ((risk-mass@risk)**2))
    tail = expit((risk[:,None]-thresholds)/max(.08*sd,.0001))
    blocks = []
    for feat in (probability,tail,attribution[:,:6],attribution[:,6:]):
        u = feat-mass@feat
        scale = np.maximum(np.sqrt(mass @ (u*u)),1e-5)
        blocks.append(u / (scale * np.sqrt(u.shape[1])))
    return np.column_stack(blocks)
