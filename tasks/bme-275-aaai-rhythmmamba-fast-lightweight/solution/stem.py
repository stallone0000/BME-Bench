import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter,sosfiltfilt


def calibrate(tokens):
    depth = -1000*tokens.reshape(len(tokens), 24, 3)
    depth -= np.median(depth, axis=0)
    r,g,b = depth.transpose(2,0,1)
    tint = .5*(r-b)
    green = g-.5*(r+b)
    chart = [0,1,2,3,20,21,22,23]
    lamp = green[:,chart].mean(1,keepdims=True)
    card_noise = np.diff(green[:,chart]-lamp,axis=0).var()/14
    motion = tint[:,4:20]-tint[:,chart].mean(1,keepdims=True)
    m = motion - np.median(motion,axis=0)
    n = len(m)
    y = green[:,4:20]-lamp
    # Identify shared transfer outside the dominant pulse band.
    sos = butter(4,[.66,2.65],btype='bandstop',fs=30,output='sos')
    def stop(z):
        return sosfiltfilt(sos,z,axis=0)
    # Alternating robust fits. Center tile errors to retain common perfusion.
    common = np.zeros_like(y)
    center = np.median(y,axis=1)
    wt = np.ones_like(y)
    M = np.stack([m,np.broadcast_to(lamp,m.shape),np.ones_like(m)],axis=2)
    base = np.cos(np.pi*(np.arange(n)[:,None]+.5)*np.arange(10)/n)
    for step in range(5):
        rhs = y-common-center[:,None]
        cov = np.einsum('tij,tik->ijk',M,wt[:,:,None]*M)
        pars = np.linalg.solve(cov+np.diag([800,6000,20]),
                               np.einsum('tij,ti->ij',M,wt*rhs)[...,None])[:,:,0]
        pars -= np.mean(pars,axis=0)
        errors = y - np.sum(M*pars[None,:,:],2)
        z = errors-common
        dev = z-np.median(z,axis=1,keepdims=True)
        wt = 1/(1+(dev/7)**4)
        def pool(a):
            return (wt*a).sum(1)/wt.sum(1)
        X = np.column_stack([base*lamp, base*pool(m)[:,None],pool(m*m),base[:,:3]])
        X[:,20] -= X[:,20].mean()
        A = stop(X)
        penalty = np.r_[400,np.full(9,1150),350,np.full(9,950),5e4,np.full(3,35)]
        cov = A.T@A+np.diag(penalty)
        rhs = A.T@stop(pool(errors))
        # Errors-in-variables correction for the reference in both axes.
        correction = .80*card_noise*(base.T@base)
        cov[:10,:10] -= correction
        rhs[:10] += correction[:,0]
        param = np.linalg.solve(cov,rhs)
        common = lamp*(base@param[:10])[:,None] + m*(base@param[10:20])[:,None]
        common += (m*m-pool(m*m).mean())*param[20]+(base[:,:3]@param[21:])[:,None]
        residual = errors-common
        center = pool(residual)
    # Occlusions inflate local chromatic innovations.
    dev = residual - np.median(residual,axis=1,keepdims=True)
    spread = np.sqrt(smooth(np.minimum(dev**2,400),6,axis=0)+1)
    confidence = np.clip(3.6/spread,.05,1)/(1+(dev/7)**4)
    confidence = np.clip(confidence,.001,1)
    mid = np.sum(residual*confidence,axis=1,keepdims=True)/confidence.sum(1,keepdims=True)
    clean = mid + np.clip(residual-mid,-6,6)
    return np.stack([np.clip(clean,-80,80),confidence],2).reshape(n,4,4,2)
