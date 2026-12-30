import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

def recover(sample):
    # Camera-specific robust regressions with nuisance illumination columns.
    y = -1000*np.log(np.maximum(sample['video'],1e-10)/sample['flat'])
    reg = np.eye(4)[sample['zone']][:,:,None,:]*sample['sensitivity'][...,None]
    diff = np.diff(np.eye(160),3,axis=0)
    lhs = np.repeat((100*diff.T@diff+1e-6*np.eye(160))[None],4,axis=0)
    rhs = np.zeros((4,160))
    for c,H in zip([slice(0,3),slice(3,4)],sample['shutter']):
        light = sample['modes'][:,:,c,:].reshape(-1,sample['modes'].shape[-1])
        A = np.c_[reg[:,:,c].reshape(-1,4),light[:,light.any(0)]]
        obs = y[...,c].reshape(160,-1)
        sd = sample['sigma'][...,c].reshape(obs.shape)
        base = (sd>0)/np.maximum(sd,1e-6)**2
        weight = base
        for step in range(8):
            atw = A.T[None]*weight[:,None]
            covariance = np.linalg.inv(atw@A+np.eye(A.shape[1])*1e-8)
            beta = (covariance@(atw@obs[:,:,None])).squeeze(-1)
            residual = (obs-beta@A.T)/np.maximum(sd,1e-6)
            weight = base/(1+(residual/(4 if step<2 else 2.5))**2)
        for k in range(4):
            mat = H.T/covariance[:,k,k]
            lhs[k] += mat@H
            rhs[k] += mat@beta[:,k]
    return np.clip(np.linalg.solve(lhs,rhs[...,None])[:,:,0].T,-3,3)

def track(pulse):
    # Multichannel variable projection, quadratic phase and three harmonics.
    t = np.arange(160)
    rates = []
    for index in range(20,141,4):
        dt = (t-index)/30
        weight = np.exp(-.25*(dt/.49)**2)
        data = pulse*weight[:,None]
        power = (abs(np.fft.rfft(data,2048,axis=0))**2).sum(1)
        initial = (46+np.argmax(power[46:228]))*1800/2048
        def residual(theta):
            phase = (theta[0]*dt+.5*theta[1]*dt**2)*np.pi/30
            phi = phase[:,None]*np.arange(1,4)
            basis = weight[:,None]*np.c_[np.sin(phi),np.cos(phi),np.ones(160)]
            return (data-basis@np.linalg.lstsq(basis,data,rcond=None)[0]).ravel()
        rates.append(least_squares(residual,[initial,0],bounds=([40,-40],[200,40])).x[0])
    return np.interp(t[20:140],np.arange(20,141,4),gaussian_filter1d(rates,.7))
