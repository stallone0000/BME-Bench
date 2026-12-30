import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import solve


def project(s):
    # Eliminate illumination in the normal equations before combining sensors.
    y = -1000 * np.log(np.maximum(s['video'], 1e-12) / s['flat'])
    design = np.eye(4)[s['zone']][:,:,None,:] * s['sensitivity'][...,None]
    estimates, roots = [], []
    for c in (slice(0,3), slice(3,4)):
        b = s['modes'][:,:,c].reshape(-1, s['modes'].shape[-1])
        d = np.column_stack((design[:,:,c].reshape(-1,4), b[:,np.any(b,axis=0)]))
        obs = y[...,c].reshape(160,-1)
        sigma = s['sigma'][...,c].reshape(obs.shape)
        precision = np.divide(1,sigma,out=np.zeros_like(sigma),where=sigma>0)
        w = precision**2
        support = 1.
        for it in range(11):
            xtw = d.T * w[:,None,:]
            gram = xtw@d + 1.e-7*np.eye(d.shape[1])
            params = np.linalg.solve(gram, xtw@obs[:,:,None])[:,:,0]
            res = (obs - params@d.T)*precision
            # Scale the influence function from a high-breakdown residual statistic.
            scale = np.maximum(1,np.median(abs(res),axis=1)*1.48)
            if it in (4,7):
                # Detect spatially coherent negative residuals from moving highlights.
                cube = np.clip(res,-8,8).reshape(160,16,16,-1)
                count = (sigma>0).reshape(cube.shape).sum(-1)
                score = gaussian_filter(cube.sum(-1),(.5,.9,.9))
                mass = gaussian_filter(count.astype(float),(.5,.9,.9))
                bright = np.maximum(-score / (.2+mass)**.5 - 1.10,0)
                edge = gaussian_filter(np.minimum(bright,1),(.25,1.30,1.30))
                support = 1/(1+(edge/.11)**5)
                support = np.repeat(support.reshape(160,-1),cube.shape[-1],axis=1)
            w = support * precision**2 / (1+(res/(4.5*scale[:,None]))**2)**1.25
        cov = np.linalg.inv(gram)[:,:4,:4]
        information = np.linalg.inv(cov)
        roots.append(np.linalg.cholesky(information).transpose(0,2,1))
        estimates.append(params[:,:4])
    return np.array(estimates),np.array(roots)


def initial(z,R,H):
    # Penalized joint inversion of the staggered integration windows.
    M = np.zeros((640,640))
    b = np.zeros(640)
    for v,r,h in zip(z,R,H):
        op = np.kron(h,np.eye(4))
        D = (r@op.reshape(160,4,-1)).reshape(640,-1)
        M += D.T@D
        b += D.T@(r@v[...,None]).ravel()
    diff = np.diff(np.eye(160),n=3,axis=0)
    M += np.kron(95*(diff.T@diff),np.eye(4)) + np.eye(640)*1.e-4
    return solve(M,b,assume_a='pos').reshape(160,4)


from scipy.signal import savgol_filter


def track(waves):
    # Iteratively refine a local sinusoid by complex demodulation, including
    # trend and overtone terms so asymmetric pulses don't bias cycle timing.
    t = np.arange(160)/30
    f0 = (np.argmax(abs(np.fft.rfft(waves.mean(1)*np.hanning(160),1800))[40:201])+40)/60
    phi = t*(2*np.pi*f0)
    for width in (.56,.45,.39):
        sd = np.clip(width/f0,.21,.51)
        window = np.exp(-.5*((t[:,None]-t[None,:])/sd)**2)
        D = np.c_[np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi),np.ones_like(t)]
        A = D.T*window[:,None,:]
        params = np.linalg.solve(A@D+np.diag([.05,.05,.65,.65,.2]), A@waves)
        phasor = params[:,0]+1j*params[:,1]
        correction = np.unwrap(np.angle(phasor.mean(1)))
        phi += savgol_filter(correction,17,3)
    return phi


def recover(s):
    z,R = project(s)
    H = s['shutter']
    p0 = initial(z,R,H)
    phi = track(p0)
    # Smooth harmonic amplitudes with shared phase. Include shutter response
    # in each fit, and keep the full cross-bed precision from demixing.
    angles = phi[:,None]*np.arange(1,4)
    D = np.c_[np.sin(angles),np.cos(angles)]
    X = np.array([np.kron(h@D,np.eye(4)) for h in H]).reshape(2,160,4,24)
    design = (R@X).transpose(1,0,2,3).reshape(160,8,24)
    b = (R@z[...,None]).transpose(1,0,2,3).reshape(160,8,1)
    normal = design.transpose(0,2,1)@design
    rhs = design.transpose(0,2,1)@b
    t = np.arange(160)/30
    W = np.exp(-.5*((t[:,None]-t[None,:])/.5)**2)
    M = (W@normal.reshape(160,-1)).reshape(160,24,24)
    ridge = np.diag(np.tile(np.repeat([1,9,32],4),2))
    coeff = np.linalg.solve(M+ridge,(W@rhs[...,0])[...,None])
    out = np.einsum('tk,tkq->tq',D,coeff.reshape(160,6,4))
    return np.clip(out,-3,3)


def read_rate(pulse):
    slope = savgol_filter(track(pulse),23,3,deriv=1,delta=1/30.)
    return np.clip(slope[20:140]*60/(2*np.pi),40.,200.)
