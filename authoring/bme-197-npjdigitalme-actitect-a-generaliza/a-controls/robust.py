import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt


def estimate_sensor(epochs):
    good = epochs[np.max(epochs[:,3:6],axis=1)<.015]
    data = np.c_[good[:,:3],np.ones(len(good)),good[:,6]-30]
    def model(p):
        a,b,c,u,v,w = p[:6]
        return np.column_stack(([[a,u,v],[u,b,w],[v,w,c]],p[6:9],p[9:]))
    def residual(p):
        return np.linalg.norm(data@model(p).T,axis=1)-1
    p = np.r_[np.ones(3),np.zeros(9)]
    p = least_squares(residual,p,loss='soft_l1',f_scale=.007).x
    return model(least_squares(residual,p,loss='cauchy',f_scale=.003).x)


def align(t, raw, bed):
    # Robust isolated-impulse rejection using fourth-order divided differences.
    y = raw.copy()
    ii = np.arange(2,len(t)-2)
    ids = ii[:,None]+np.arange(-2,3)
    stamps = t[ids]
    co = []
    for i in range(5):
        delta = stamps[:,i,None]-stamps
        delta[:,i] = 1
        co.append(1/delta.prod(axis=1))
    co = np.array(co).T
    co /= np.linalg.norm(co,axis=1,keepdims=True)
    for thresh in (.135,.078):
        response = np.abs(np.einsum('ij,ijk->ik',co,y[ids]))
        bad = (response>thresh)&(response==maximum_filter1d(response,5,axis=0))
        for j in range(3):
            keep = np.ones(len(t),bool)
            keep[ii[bad[:,j]]] = False
            y[~keep,j] = CubicSpline(t[keep],y[keep,j])(t[~keep])
    return CubicSpline(t,y)(np.arange(len(bed))/100)


def channels(x, bed):
    h = butter(4,1.4,btype='highpass',fs=100,output='sos')
    target = sosfiltfilt(h,x,axis=0)
    z = np.lib.stride_tricks.sliding_window_view(np.pad(bed,(15,0)),16).copy()
    return target,sosfiltfilt(h,z,axis=0).copy(),z


def robust_fit(z,y,prior):
    w = np.ones(len(z))
    for scale in (.06,.034,.022,.018,.017):
        h = z.T*w
        beta = np.linalg.solve(h@z+.002*np.eye(z.shape[1]),h@y+.002*prior)
        e = y-z@beta
        w = 1/(1+np.sum(e**2,axis=1)/scale**2)
    return beta


def fixed(time, calibrated, bed):
    x = align(time,calibrated,bed)
    y,z,raw = channels(x,bed)
    return x-raw@robust_fit(z,y,0.)


def reconstruct(time, calibrated, bed):
    x = align(time,calibrated,bed)
    y,z,raw = channels(x,bed)
    n = len(x)
    output = np.zeros_like(x)
    mass = np.zeros(n)
    # Interpolate local-constant transfer functions estimated in overlapping
    # tapered frames. Long supports stabilize fits during large wrist motion.
    for width,alpha in [(435,.40),(235,.60)]:
        taper = np.hanning(2*width+1)
        for center in range(0,n+width,width//2):
            left,right = max(0,center-width),min(n,center+width+1)
            if right-left < 50:
                continue
            part = slice(left,right)
            weights = taper[left-center+width:right-center+width]*alpha
            beta = robust_fit(z[part],y[part],0.)
            pred = z[part]@beta
            err = (y[part]-pred)
            effective = np.mean(1/(1+(err**2).sum(1)/.022**2))
            weights = weights*max(effective,.04)**2
            output[part] += (raw[part]@beta)*weights[:,None]
            mass[part] += weights
    cleaned = x-output/mass[:,None]
    slow = sosfiltfilt(butter(3,1.1,fs=100,output='sos'),cleaned,axis=0)
    hf = cleaned-slow
    local = uniform_filter1d((hf**2).sum(1),25)
    floor = np.median(local)
    gain = np.clip((local-.82*floor)/(1.8*floor),.29,1.)
    return slow+gain[:,None]*hf
