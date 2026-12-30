import numpy as np
from scipy.ndimage import gaussian_filter1d

def norm(x):
    return (x-x.mean())/x.std()

def pulse(g, n, hr, swing=.09, reflection=.24, width=1., irregular=0):
    t = np.arange(-160,n+160)/60
    phase = g.uniform(0,6.28)
    rate = g.uniform(.14,.34)
    resp = np.sin(phase + 2*np.pi*rate*t)
    x = np.zeros_like(t)
    start = -2.5 + g.uniform(0,.7)
    rise = width*g.uniform(.145,.20)*(75/hr)**.36
    delay = g.uniform(.24,.33)*(75/hr)**.52
    k=0
    while start<t[-1]:
        a = t-start
        b = np.sin(phase+2*np.pi*rate*start)
        rr = 60/hr*(1+swing*(.56*b + .44*np.sin(1.03*start))+g.normal(0,.019))
        if k%7 in (2,3):
            rr *= 1 + irregular*(-1 if k%7==2 else 1)
        r = rise*(1+.045*b+g.normal(0,.02))
        q = np.maximum(a/r,0)
        w = q**3.2*np.exp(3.2*(1-q))
        d = delay*(1+.05*b+g.normal(0,.025))
        w += reflection*(1+.14*b)*np.exp(-.5*((a-r-d)/(.25*d))**2)
        w -= (.045+.32*reflection)*np.exp(-.5*((a-r-.64*d)/(.105*d))**2)
        x += (1+.1*b+g.normal(0,.04))*w
        start += rr
        k+=1
    return norm(gaussian_filter1d(x,.60)[160:-160])

def streams(x):
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest')
