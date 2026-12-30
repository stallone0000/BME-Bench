import ctypes as ct
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter
import numpy as np
from scipy.optimize import minimize


def fit_lamp(optics):
    modes = optics['modes']
    y = np.log(optics['witness'])
    s = float(optics['ref'])
    beta = np.median(y, axis=0) @ np.linalg.pinv(modes.T)
    for _ in range(6):
        r = (y-beta@modes.T)/(3*s)
        weights = 1/(1+r**4)
        a = modes.T @ (weights.sum(0)[...,None]*modes)
        b = (weights*y).sum(0)@modes
        beta = np.linalg.solve(a,b[...,None])[...,0]
    return np.exp(beta@modes.T)


evaluate = ct.CDLL(str(Path(__file__).with_name('scan.so'))).evaluate
evaluate.restype = ct.c_double
evaluate.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double] + [
    np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')]*10


def initialize(path, mixed, scale, h, w):
    # Undo electronic persistence for the starting point only.
    opt = path.optics
    r = opt['retention']
    count = mixed*scale
    last = np.zeros_like(count)
    last[:h,1:] = count[:h,:-1]
    last[h:,:-1] = count[h:,1:]
    last[h:,-1] = opt['turn']*count[:h,-1]
    apparent = (count-last*r)/((1-r)*scale)
    valid = (path.raw < 1023) & (apparent > .04) & (apparent < 1.05)
    b = np.column_stack([opt['basis'],opt['modes'][:,4]])
    logy = -np.log(apparent.clip(.04,1.))
    p = np.array([.3,.35,.25,.15,.43,0.])
    products = (b[:,:,None]*b[:,None,:]).reshape(100,36)
    for s in (.3,.09,.04,.025):
        weight = valid/(1+((logy-p@b.T)/s)**2)
        lhs = (weight@products).reshape(2*h,w,6,6)
        rhs = (logy*weight)@b
        p = np.linalg.solve(lhs+.002*np.eye(6),rhs[...,None])[...,0]
    # Estimate the shared pickoff colour from the tissue spectra.
    bias = np.median(p[...,5],axis=0)
    p = p[...,:5]
    track = opt['track']
    d = gaussian_filter1d(median_filter(track,3), 1.15)
    # Estimate vertical alignment once using apparent total blood loads.
    # Fit robustly to the tissue and tracking channels, with a curvature cost.
    from scipy.ndimage import gaussian_filter
    from scipy.optimize import least_squares
    blood = gaussian_filter(p[...,2:4].sum(-1),(.6,.6))
    y,x = np.mgrid[:h,:w]
    def register(offset):
        u=(y+offset).clip(0,h-1)
        i=u.astype(int)
        pred=blood[i,x]+(u-i)*(blood[(i+1).clip(max=h-1),x]-blood[i,x])
        return np.r_[((pred-blood[h:])/.022).ravel(),
                     (offset-track)/opt['track_sd'],np.diff(offset,2)/.15]
    d = least_squares(register,d,loss='soft_l1',max_nfev=20).x
    u = (y-d).clip(0,h-1)
    i = u.astype(int)
    back = p[h+i,x]+(u-i)[...,None]*(p[h+(i+1).clip(max=h-1),x]-p[h+i,x])
    mid = (.58*p[:h]+.42*back).clip(.01,.97)
    return np.dstack([mid, .14*mid[...,2:4].sum(-1)]), d, bias


def reconstruct(path):
    gain = fit_lamp(path.optics)
    mixed = (path.raw-path.calibration.dark_image)/(path.calibration.white_image*gain)
    opt = path.optics
    B = opt['basis']
    sd = np.sqrt(opt['sd']**2+1/12)
    scale = path.calibration.white_image * gain
    h,w = opt['mask'].shape
    base, d0, bias = initialize(path, mixed, scale, h, w)
    data = np.ascontiguousarray(mixed*scale)
    weight = np.ascontiguousarray(((path.raw>0)&(path.raw<1023))/sd)
    gain = gain*np.exp(-bias[:,None]*opt['modes'][:,4])
    scale = path.calibration.white_image*gain
    kernels = np.stack([opt['psf'],opt['back_psf']])
    decay = opt['retention']
    drive = np.ascontiguousarray(scale*(1-decay))
    times = opt['times'][:,None,:,None]-.5
    direction = np.array([0.,0.,-1.,1.,0.])
    center = np.median(base,axis=(0,1))
    slope = np.exp(-B@center[:5])*np.median(scale,axis=(0,1))/sd
    jac = slope[:,None]*B

    # Joint curvature on the mid-exposure tissue and oxygen exchange.
    # Directional covariance accommodates vessel and hydrated patch boundaries.
    dirs = np.array([[0,.25,.18,.82,.02,.17],[0,0,-.6,.95,.90,0.]])
    cov = np.diag(np.square([.009,.006,.009,.009,.008,.006]))
    cov += dirs.T @ np.diag(np.square([.095,.036])) @ dirs
    bend = np.linalg.inv(np.linalg.cholesky(cov)).T
    reg = np.diag(1/np.array([.027,.023,.021,.027,.022,.012]))
    reg[2:4,5] = -.14*reg[5,5]
    curvature = np.zeros((6,6))
    curvature[:5,:5] = .7*jac.T@jac
    curvature[5,5] = .064*np.sum((jac@direction)**2)
    transform = np.linalg.inv(np.linalg.cholesky(
        curvature + .6*reg@reg.T + 3*bend@bend.T))
    # Fit specimen-arm corrections in orthonormal spectral coordinates.
    # The pickoff has one poorly constrained colour direction.
    modes = np.linalg.qr(opt['modes'][:,::-1])[0]
    lamp_sd = np.full(5, float(opt['ref'])/np.sqrt(2.7))
    lamp_sd[0] = .35
    lamp_scale = .00085
    x0 = np.r_[((base-center)@np.linalg.inv(transform)).ravel(), np.zeros(6*w)]
    # Registration is fixed during radiometric fitting.
    def objective(vector, width):
        pars = vector[:-6*w].reshape(h,w,6)@transform+center
        beta = vector[-6*w:-w].reshape(w,5)*lamp_scale
        flux = drive*np.exp(beta@modes.T)
        d = d0
        timed = pars[None,...,:5]+times*pars[None,...,5:]*direction
        image = np.exp(np.clip(-timed@B.T,-7.,1.))
        adj = np.zeros_like(image)
        motion = np.zeros(w)
        lamp = np.zeros((w,100))
        loss = evaluate(h,w,float(opt['turn']),width,image,d,flux,data,
                        weight,kernels,decay,adj,motion,lamp)
        gtime = -(adj*image)@B
        g = np.empty_like(pars)
        g[...,:5] = gtime.sum(0)
        g[...,5] = ((gtime@direction)*times[...,0]).sum(0)
        for axis in (0,1):
            v = pars.swapaxes(axis,0)
            gv = g.swapaxes(axis,0)
            for order,mat,lam in ((1,reg,.24),(2,bend,.65)):
                delta = np.diff(v,n=order,axis=0)@mat
                soft = np.sqrt(1+delta**2)
                loss += lam*soft.sum()
                q = lam*(delta/soft)@mat.T
                if order == 2:
                    gv[:-2] += q
                    gv[1:-1] -= 2*q
                    gv[2:] += q
                else:
                    gv[:-1] -= q
                    gv[1:] += q
        dr = d-opt['track']
        loss += .5*dr@dr/opt['track_sd']**2
        motion += dr/opt['track_sd']**2
        dd = np.diff(d,n=2)/.15
        norm = np.sqrt(1+dd**2)
        loss += 2*norm.sum()
        motion += np.diff(2*dd/norm/.15,n=2,prepend=[0.,0.],append=[0.,0.])
        loss += .5*np.sum((beta/lamp_sd)**2)
        glamp = (lamp@modes + beta/lamp_sd**2)*lamp_scale
        return loss, np.r_[(g@transform.T).ravel(), glamp.ravel(), np.zeros_like(motion)]

    for width,steps in [(28.,27),(8.,34),(4.7,49)]:
        opt_result = minimize(objective,x0,args=(width,),jac=True,method="L-BFGS-B",
                              options=dict(maxiter=steps,ftol=1.e-11,maxcor=7))
        x0 = opt_result.x
    beta = x0[-6*w:-w].reshape(w,5)*lamp_scale
    corrected = np.clip(gain*np.exp(beta@modes.T),.4,2.5)
    p = x0[:-6*w].reshape(h,w,6)@transform+center
    return corrected, p


def endpoints(p):
    direction = np.array([0.,0.,-1.,1.,0.])
    mid = p[...,:5].clip(.001,.999)
    total = mid[...,2:4].sum(-1,keepdims=True)
    mid[...,2:4] *= total.clip(.101,.999)/total
    delta = np.clip(.5*p[...,5:],0.,mid[...,2:4].min(-1,keepdims=True))
    return np.concatenate([mid-delta*direction,mid+delta*direction])
