import numpy as np
from scipy.ndimage import uniform_filter


def metrics(truth, pred, mask):
    a,b,v = truth
    p,q,w = pred
    def rms(x):
        return np.sqrt(np.mean(x*x))
    def local(x):
        return uniform_filter(x,(1,3,3,3),mode='constant',cval=0.)
    mu,mw = local(v),local(w)
    lum = (2*mu*mw+.01)/(mu**2+mw**2+.01)
    con = (2*(local(v*w)-mu*mw)+.03)/(local(v*v+w*w)-mu**2-mw**2+.03)
    active = np.abs(b)>=.5
    quiet = np.abs(b)<=.04
    return np.array([rms(a-p)/rms(a), rms((v-w)[:,mask])/rms(v[:,mask]),
                     np.mean((1-lum*con)[:,mask]), rms((b-q)[active]),rms(q[quiet])])
