import numpy as np

def fit_lamp(opt):
    return np.ones_like(opt['witness'][0])

def restore(path, mixed, gain):
    base = path.optics['basis']
    p = (-np.log(mixed.clip(.05,1)) @ np.linalg.pinv(base.T)).clip(.01,.99)
    total = p[...,2:4].sum(-1, keepdims=True)
    p[...,2:4] *= total.clip(.11,.99)/total
    return p
