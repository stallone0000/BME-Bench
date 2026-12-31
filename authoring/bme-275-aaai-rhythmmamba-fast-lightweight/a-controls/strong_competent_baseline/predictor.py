import numpy as np
from scipy.ndimage import gaussian_filter1d as sm
from scipy.signal import butter,sosfiltfilt
from scipy.linalg import solveh_banded

RAD = 2*np.pi/1800


def initialize(x):
    # Ridge path with a limited rate of change and phase-sensitive refinement.
    grid = np.arange(46,151,2)
    idx = np.arange(0,len(x),6)
    d = np.arange(-60,61)
    chunks = np.pad(x,60)[idx[:,None]+60+d]
    bank = np.exp(-1j*RAD*d[:,None]*grid)*np.exp(-.5*(d[:,None]/20)**2)
    z = np.einsum("ij,jk->ik",chunks,bank)
    power = abs(z)**2
    cost = power/np.median(power.max(1))
    penalty = .006*(grid[:,None]-grid)**2
    back = []
    for i in range(1,len(idx)):
        v = cost[i-1]-penalty
        back.append(v.argmax(1))
        cost[i] += v.max(1)
    path = [cost[-1].argmax()]
    for b in back[::-1]:
        path.append(b[path[-1]])
    path = path[::-1]
    t = np.arange(len(x))
    p = RAD*np.cumsum(np.interp(t,idx,grid[path]))
    err = np.unwrap(np.angle(z[np.arange(len(idx)),path]*np.exp(-1j*p[idx])))
    return p+np.interp(t,idx,err)


def predict(channels):
    x = channels.mean(1)
    x += .24*np.gradient(x)
    x = sosfiltfilt(butter(3,[.52,8],fs=30,btype='bandpass',output='sos'),x)
    x /= x.std()
    p = initialize(x)
    # Complex local harmonic regression in the moving phase coordinate,
    # with two rounds of phase correction and pooled morphology shrinkage.
    for _ in range(2):
        z = 2*sm(x*np.exp(-1j*p),15)
        p += sm(np.angle(z),7)
    amp = 2*sm(x*np.cos(p),14)
    y = amp*np.cos(p)
    for h in [2,3]:
        carrier = np.exp(1j*h*p)
        coef = 2*sm(x*carrier.conj(),34)
        global_coef = (amp@coef)/(amp@amp)
        y += np.real((.75*global_coef*amp+.25*coef)*carrier)
    rate = np.clip(sm(np.gradient(p),6)/RAD,45,150)
    for i in range(1,len(rate)):
        rate[i] = min(max(rate[i],rate[i-1]-1.95),rate[i-1]+1.95)
    return np.column_stack([np.clip(y/y.std(),-6,6),rate])
