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


def update(residual, grad, weight, state, penalty, inertia):
    # Minimize local quadratic loss with second-difference penalty.
    n = len(state)
    c = np.diff(state,2)
    rhs = weight*grad*residual-penalty*np.diff(np.pad(c,2),2)
    ab = np.zeros((3,n))
    ab[0] = weight*grad*grad+inertia+6*penalty
    ab[0,[0,-1]] -= 5*penalty
    ab[0,[1,-2]] -= penalty
    ab[1,:-1] = -4*penalty
    ab[1,[0,-2]] = -2*penalty
    ab[2,:-2] = penalty
    return state+solveh_banded(ab,rhs,lower=True)


def predict(channels):
    x = channels.mean(1)
    x = x+.23*np.gradient(x)
    x = sosfiltfilt(butter(3,[.48,8],fs=30,btype='bandpass',output='sos'),x)
    x /= np.std(x)
    phase = initialize(x)
    amp = np.ones_like(x)
    w = np.ones_like(x)
    orders = np.array([1,2,3])
    for step in range(7):
        e = np.exp(1j*orders*phase[:,None])
        basis = np.column_stack([e.real,e.imag[:,1:]])
        a = amp[:,None]*basis
        beta = np.linalg.solve(a.T@(w[:,None]*a)+np.diag([1,12,22,12,22]),a.T@(w*x))
        shape = basis@beta
        slope = np.column_stack([-orders*e.imag,orders[1:]*e.real[:,1:]])@beta
        amp = np.clip(update(x-amp*shape,shape,w,amp,80000,.05),.32,2.2)
        residual = x-amp*shape
        w = 1/(1+(residual/1.6)**2)
        phase = update(residual,amp*slope,w,phase,78000,.06)
    rate = np.clip(np.gradient(phase)/RAD,45,150)
    for i in range(1,len(rate)):
        rate[i] = min(max(rate[i],rate[i-1]-1.95),rate[i-1]+1.95)
    e = np.exp(1j*orders*phase[:,None])
    wave = amp*(np.column_stack([e.real,e.imag[:,1:]])@beta)
    return np.column_stack([np.clip(wave,-5.9,5.9),rate])
