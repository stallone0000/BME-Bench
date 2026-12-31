import numpy as np

def norm(x):
    x = x-x.mean()
    return x/np.sqrt(np.mean(x*x))

def rms(x):
    return np.sqrt(np.mean(x*x))

def score(pred, pulse, rate):
    assert pred.shape == (len(rate),2) and np.isfinite(pred).all()
    y, hr = pred.T
    assert abs(y).max() <= 6 and y.std() >= .05
    assert hr.min() >= 45 and hr.max() <= 150 and abs(np.diff(hr)).max() <= 2
    sl = slice(60,-60)
    a,b = norm(y[sl]),norm(pulse[sl])
    def env(x):
        return np.sqrt(np.convolve(x*x,np.ones(45)/45,'valid'))
    e = (hr-rate)[sl]
    return np.array([rms(a-b),rms(np.diff(a-b))/rms(np.diff(b)),
                     np.mean(abs(env(a)-env(b))), np.mean(abs(e)),
                     np.mean(abs(e[30:]-e[:-30]))])
