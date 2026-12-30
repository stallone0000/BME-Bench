import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, sosfreqz
from scipy.ndimage import map_coordinates, gaussian_filter1d
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

# Small matrix batches run best without nested thread pools.
threadpool_limits(limits=1)


def interp(x, t):
    return np.stack([map_coordinates(axis,[t],order=3,mode='constant')
                     for axis in x.T],axis=-1)


def profile(grid, lengths, offsets):
    u = grid[...,None]-offsets
    return np.exp(-.5*(u/lengths)**2)


def shape(grid, template):
    # Learn a compact smooth vector template with separate waves.
    offsets = np.array([-26.,-4,0,4,36])
    widths = np.array([4.,1.6,1.9,2.,8.])
    init = np.r_[offsets,widths]
    def residual(z, ret=False):
        A = profile(grid,z[5:],z[:5])
        v = np.linalg.lstsq(A,template,rcond=None)[0]
        if ret:
            return v
        return (A@v-template).ravel()
    w = widths*np.array([1.,1.,.8,1.,1.])
    opt = least_squares(residual, init, bounds=(np.r_[offsets-w,.55*widths],
                          np.r_[offsets+w,1.6*widths]),max_nfev=18)
    return opt.x[5:],opt.x[:5],residual(opt.x,True)


def restore(x, fsd, adult):
    if adult:
        return multiband(x, fsd)
    cutoff = 51
    y = sosfiltfilt(butter(5,cutoff,fs=250,output='sos'),x,axis=0)
    amp = np.linalg.norm(y,axis=-1)
    centers = find_peaks(amp, distance=47,
                         height=np.percentile(amp,98)*.70)[0].astype(float)
    if len(centers)<3:
        return y
    grid = np.arange(-37,57)
    short = np.arange(-6,7)
    for scale in [1,.28,.08]:
        temp = interp(y, centers[:,None]+short).mean(axis=0)
        shift = np.arange(-3,4)*scale
        test = interp(y, centers[:,None,None]+shift[:,None]+short)
        centers += shift[(test*temp).sum((2,3)).argmax(1)]
    beats = interp(y, centers[:,None]+grid)
    valid = ((centers[:,None]+grid>=0)&(centers[:,None]+grid<=len(y)-1))
    template = beats.sum(0)/np.maximum(valid.sum(0)[:,None],1)
    widths,offsets,v = shape(grid,template)
    # Local posterior for three-component amplitudes, sub-sample phase
    # and dilation of each complex. Refit after adjacent tails are removed.
    idx = np.rint(centers).astype(int)[:,None]+grid
    ok = (idx>=0)&(idx<len(y))
    ids = idx.clip(0,len(y)-1)
    sigma = fsd[ids]
    gain = np.maximum(.038*np.linalg.norm(v,axis=1),.001*np.linalg.norm(v))
    penalty = np.diag(np.r_[np.repeat(1/gain**2,3),.2,1/.026**2])
    scale = np.ones(len(centers))
    dt = np.zeros(len(centers))
    coef = np.broadcast_to(v,(len(centers),5,3)).copy()
    values = np.zeros_like(beats)
    pred = np.zeros_like(y)
    for i in range(5):
        u = (idx-centers[:,None]-dt[:,None])/scale[:,None]
        B = profile(u,widths,offsets)
        model = B@coef
        deriv = (B*(u[...,None]-offsets)/widths**2)@coef/scale[:,None,None]
        jac = np.empty((*model.shape,17))
        jac[...,:15]=(B[:,:,None,:,None]*np.eye(3)[:,None,:]).reshape(*model.shape,15)
        jac[...,15]=deriv
        jac[...,16]=deriv*u[...,None]
        weight = ok/sigma**2
        J = jac.reshape(len(centers),-1,17)
        jt = (jac*weight[...,None,None]).reshape(J.shape).transpose(0,2,1)
        residual = x[ids]-model-(pred[ids]-values)
        prior = np.c_[(coef-v).reshape(len(centers),-1),dt,scale-1]
        delta = np.linalg.solve(jt@J+penalty,(jt@residual.reshape(len(centers),-1,1)
                               -(prior@penalty)[...,None]))[...,0]
        coef += delta[:,:15].reshape(coef.shape)
        dt += delta[:,15]
        scale = np.clip(scale+delta[:,16],.87,1.13)
        u = (idx-centers[:,None]-dt[:,None])/scale[:,None]
        values = profile(u,widths,offsets)@coef
        pred.fill(0)
        np.add.at(pred,idx[ok],values[ok])
    # Unmodelled edge beats and outliers
    err = y-pred
    energy = np.linalg.norm(err,axis=-1)/fsd
    mix = np.clip((energy-2.1)/2,0.,1.)
    return pred+mix[:,None]*err

def multiband(x, fsd):
    # Redundant multiband, noise-calibrated local Wiener estimates.
    cuts = [7,15,26,38]
    prev = np.zeros_like(x)
    last = 0
    total = np.zeros_like(x)
    for cutoff, width in zip(cuts,[6,4,2.5,1.6]):
        sos = butter(4,cutoff,fs=250,output='sos')
        filtered = sosfiltfilt(sos,x,axis=0)
        resp = abs(sosfreqz(sos)[1])**2
        band = filtered-prev
        noise = fsd**2*np.mean((resp-last)**2)
        power = gaussian_filter1d(np.mean(band**2,axis=-1),width)
        gain = np.clip(1-1.25*noise/(power+1e-18),.08,1.)
        total += band*gain[:,None]
        prev,last = filtered,resp
    return total

def recover(solver, field, r, lead, state):
    W = state
    inv = np.linalg.pinv(W@lead) @ W
    raw = (inv @ field.transpose(0,2,1)).transpose(0,2,1)
    sd = np.sqrt(np.diagonal(inv@np.cov(solver.noise.T)@inv.transpose(0,2,1),
                            axis1=1,axis2=2))
    out = raw.reshape(-1,2,3).copy()
    for i in range(2):
        fsd = np.repeat(np.sqrt((sd.reshape(-1,2,3)[:,i]**2).mean(1)),250)
        out[:,i] = restore(out[:,i],fsd,i==1)
    return out.reshape(*field.shape[:2],2,3)
