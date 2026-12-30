import numpy as np
from phantoms import readout


def rms(x):
    return np.sqrt(np.mean(x.reshape(len(x),-1)**2,axis=1)).mean()


def evaluate(p, target, prob, model, step):
    if step.dtype != np.float64 or step.shape != target.shape or not np.isfinite(step).all():
        raise ValueError("invalid field")
    if step.min() < -1e-8 or step.max() > 6+1e-8 or np.diff(step,axis=1).min() < -1e-8:
        raise ValueError("dose or range")
    y = model.transport(step)
    if y.min() < -1e-8:
        raise ValueError("negative intensity")
    order = model.score.argsort(1)[:,None]
    final = np.take_along_axis(model.score[:,None]+step, order, axis=2)
    if np.diff(final,axis=2).min() < -1e-8:
        raise ValueError("rank reversal")
    err = step-target
    mean = rms(np.linalg.norm((y-model.transport(target)).mean(2),axis=2))
    local = np.take_along_axis(err,order,axis=2)
    optical = readout(model,p,step)
    hell = np.sqrt(.5*np.mean(np.sum((np.sqrt(optical)-np.sqrt(prob))**2,axis=-1),axis=(1,2))).mean()
    return np.array([rms(err),mean,rms(np.diff(local,axis=2)),rms(np.diff(err,axis=1)),hell])
