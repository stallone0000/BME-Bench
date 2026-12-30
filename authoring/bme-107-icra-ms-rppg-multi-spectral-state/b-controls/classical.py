import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline

def extract(s):
    video = s['video']
    d = -1000*np.log(np.where(video>0,video/s['flat'],1))
    region = np.eye(4)[s['zone']][:,:,None,:]*s['sensitivity'][...,None]
    design = np.concatenate([region,s['modes']],axis=-1)
    width = design.shape[-1]
    # Per-exposure robust regression followed by inverse variance fusion.
    lhs = np.zeros((4,160,160))
    rhs = np.zeros((4,160))
    for sl,h in zip([slice(3),slice(3,4)],s['shutter']):
        X = design[:,:,sl].reshape(-1,width)
        Y = d[...,sl].reshape(160,-1)
        sd = s['sigma'][...,sl].reshape(160,-1)
        scale = np.where(sd>0,1/np.maximum(sd,1e-9),0)
        weight = scale**2
        for it in range(7):
            xt = X.T*weight[:,None]
            gram = xt@X+np.eye(width)*1e-8
            coef = np.linalg.solve(gram,xt@Y[...,None])[...,0]
            err = (Y-coef@X.T)*scale
            weight = scale**2/np.maximum(1,np.abs(err)/1.5)
        invvar = 1/np.diagonal(np.linalg.inv(gram),axis1=1,axis2=2)[:,:4].T
        w = h.T*invvar[:,None,:]
        lhs += w@h
        rhs += (w@coef[:,:4].T[...,None])[...,0]
    D = np.diff(np.eye(160),n=3,axis=0)
    result = np.linalg.solve(lhs+180*(D.T@D)+1e-6*np.eye(160),rhs[...,None])[...,0].T
    return result.clip(-3,3)

def track(p):
    # Local linear chirp, profile the three harmonic quadratures for each region.
    grid = np.arange(20,140,7)
    ts = (np.arange(160)-grid[:,None])/30
    freq = []
    for t in ts:
        wt = np.exp(-.5*(t/.58)**2)
        spectrum = np.linalg.norm(np.fft.rfft(p*wt[:,None],1800,axis=0),axis=1)
        bpm = 40+np.argmax(spectrum[40:201])
        def residual(v):
            phi = (2*np.pi/60)*(v[0]*t+.5*v[1]*t**2)
            angles = phi[:,None]*np.arange(1,4)
            A = np.column_stack([np.cos(angles),np.sin(angles)])*wt[:,None]
            b = p*wt[:,None]
            return (A@np.linalg.lstsq(A,b,rcond=None)[0]-b).ravel()
        freq.append(least_squares(residual,[bpm,0.],bounds=([40,-40],[200,40])).x[0])
    return CubicSpline(grid,freq)(np.arange(20,140)).clip(40,200)
