import ctypes as ct
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter
import numpy as np
from threadpoolctl import threadpool_limits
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
evaluate.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_double] + [
    np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')]*12


def initialize(path, mixed, scale, h, w):
    # Undo electronic persistence for the starting point only.
    opt = path.optics
    r = opt['retention']
    count = mixed*scale
    last = np.zeros_like(count)
    last[:h,1:] = count[:h,:-1]
    last[h:,:-1] = count[h:,1:]
    last[h:,-1] = opt['turn']*count[:h,-1]
    instant = (count-last*r)/(1-r)
    z = np.zeros((h,1))
    for n, plane in enumerate(np.split(instant,2)):
        if n:
            z *= opt['survival']
        for x in (range(w) if not n else reversed(range(w))):
            plane[:,x] -= z*opt['glow']
            m = plane[:,x,:46].clip(0,600).mean(1,keepdims=True)
            z = opt['lag']*z + (1-opt['lag'])*m/(1+m/400)
    instant[h:] /= np.exp(opt['pilot'][:,None]*opt['filter'])
    apparent = instant/scale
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
    # Separate filter calibration using the paired log spectra. Remove
    # tissue variation independently per spectral arm, since they see
    # different sites. The common-mode lamp error cancels in the ratio.
    from scipy.optimize import least_squares
    blocks = np.zeros((100,10))
    blocks[:46,:5] = opt['basis'][:46]
    blocks[46:,5:] = opt['basis'][46:]
    template = opt['filter'] - blocks@np.linalg.lstsq(blocks,opt['filter'],rcond=None)[0]
    ok = valid[:h]&valid[h:]
    diff = logy[:h]-logy[h:]
    # Smooth each residual against the projected tissue modes with Tukey weights.
    theta = diff@np.linalg.pinv(blocks.T)
    for _ in range(3):
        residual = diff-theta@blocks.T
        wt = ok*np.maximum(0,1-(residual/.15)**2)**2
        gram = blocks.T@(wt[...,None]*blocks)
        theta = np.linalg.solve(gram+1e-4*np.eye(10),((wt*diff)@blocks)[...,None])[...,0]
    residual = diff-theta@blocks.T
    raw = opt['pilot'] + ((residual*wt)@template)/(wt@(template**2)+1e-8)
    col = np.median(raw,axis=0)
    se = np.maximum(.005,1.86*np.median(abs(raw-col),axis=0)/np.sqrt(h))
    def errors(q):
        return np.r_[(q-opt['pilot'])/opt['pilot_sd'],(q-col)/se,np.diff(q,2)/.02]
    filter_est = least_squares(errors,opt['pilot'],loss='soft_l1').x
    # Estimate the shared pickoff colour from the tissue spectra.
    bias = np.median(p[...,5],axis=0)
    p = p[...,:5]
    track = opt['track']
    d = gaussian_filter1d(median_filter(track,3), 1.15)
    y,x = np.mgrid[:h,:w]
    from scipy.ndimage import gaussian_filter
    strain = gaussian_filter1d(opt['strain'],1.)
    for sigma in (1.,.48):
        blood = gaussian_filter(p[...,2:4].sum(-1), (sigma,.55))
        def residual(v):
            trans, stretch = v.reshape(2,w)
            sample = (y+trans+stretch*(2*y/(h-1)-1)).clip(0,h-1)
            lo = sample.astype(int)
            aligned = blood[lo,x]+(sample-lo)*(blood[(lo+1).clip(max=h-1),x]-blood[lo,x])
            return np.r_[((aligned-blood[h:])/.019).ravel(),
                         (trans-track)/opt['track_sd'], (stretch-opt['strain'])/opt['strain_sd'],
                         np.diff(trans,2)/.16, np.diff(stretch,2)/.09]
        fit = least_squares(residual,np.r_[d,strain],loss='soft_l1',max_nfev=13)
        d,strain = fit.x.reshape(2,w)
    u = (y-d).clip(0,h-1)
    i = u.astype(int)
    back = p[h+i,x]+(u-i)[...,None]*(p[h+(i+1).clip(max=h-1),x]-p[h+i,x])
    mid = (.58*p[:h]+.42*back).clip(.01,.97)
    return np.dstack([mid, .14*mid[...,2:4].sum(-1)]), np.stack([d,strain]), bias, filter_est


@threadpool_limits.wrap(limits=1, user_api="blas")
def reconstruct(path):
    gain = fit_lamp(path.optics)
    mixed = (path.raw-path.calibration.dark_image)/(path.calibration.white_image*gain)
    opt = path.optics
    B = opt['basis']
    sd = np.sqrt(opt['sd']**2+1/12)
    scale = path.calibration.white_image * gain
    h,w = opt['mask'].shape
    base, d0, bias, drift0 = initialize(path, mixed, scale, h, w)
    data = np.ascontiguousarray(mixed*scale)
    weight = np.ascontiguousarray(((path.raw>0)&(path.raw<1023))/sd)
    gain = gain*np.exp(-bias[:,None]*opt['modes'][:,4])
    scale = path.calibration.white_image*gain
    kernels = np.stack([opt['psf'],opt['back_psf']])
    decay = opt['retention']
    drive = np.ascontiguousarray(scale)
    drive[h:] *= np.exp(drift0[:,None]*opt['filter'])
    times = opt['times'][:,None,:]**opt['power']-.5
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
    x0 = np.r_[((base-center)@np.linalg.inv(transform)).ravel(), np.zeros(5*w)]
    def objective(vector, width):
        pars = vector[:-5*w].reshape(h,w,6)@transform+center
        beta = vector[-5*w:].reshape(w,5)*lamp_scale
        flux = drive*np.exp(beta@modes.T)
        d = d0
        # At half dose let M be oxygen and L the instantaneous loss per dose.
        # O(u)=M exp(-(u-.5)L/M). Continue smoothly near unphysical trials.
        M = pars[...,2]
        denom = np.maximum(M,.045)
        rate = pars[...,5]/denom
        arg = times*rate
        ratio = np.exp(-np.clip(arg,-2,2))
        timed = pars[None,...,:5] + (M*(1-ratio))[...,None]*direction
        od = timed@B.T
        image = np.exp(np.clip(-od,-7.,1.))
        adj = np.zeros_like(image)
        motion = np.zeros_like(d)
        lamp = np.zeros((2,w,100))
        loss = evaluate(h,w,float(opt['turn']),width,float(opt['lag']),float(opt['survival']),
                        image,d,flux,data,weight,kernels,decay,opt['glow'],opt['offset'],
                        adj,motion,lamp)
        gtime = -(adj*image*((od<7)&(od>-1)))@B
        g = np.empty_like(pars)
        g[...,:5] = gtime.sum(0)
        gd = gtime@direction
        active = ratio*(np.abs(arg)<2)
        g[...,2] += (gd*(1-ratio-active*arg*(M>.045))).sum(0)
        g[...,5] = (gd*active*times*(M/denom)).sum(0)
        for axis in (0,1):
            v = pars.swapaxes(axis,0)
            gv = g.swapaxes(axis,0)
            for order,mat,lam in ((1,reg,.24),(2,bend,.88)):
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
        loss += .5*np.sum((beta/lamp_sd)**2)
        glamp = (lamp.sum(0)@modes + beta/lamp_sd**2)*lamp_scale
        return loss, np.r_[(g@transform.T).ravel(), glamp.ravel()]

    for width,steps in [(28.,34),(9.,40),(4.9,61)]:
        opt_result = minimize(objective,x0,args=(width,),jac=True,method="L-BFGS-B",
                              options=dict(maxiter=steps,ftol=1.e-11,maxcor=7))
        x0 = opt_result.x
    beta = x0[-5*w:].reshape(w,5)*lamp_scale
    corrected = np.clip(gain*np.exp(beta@modes.T),.4,2.5)
    p = x0[:-5*w].reshape(h,w,6)@transform+center
    return corrected, p


def endpoints(p):
    direction = np.array([0.,0.,-1.,1.,0.])
    mid = p[...,:5].clip(.001,.999)
    total = mid[...,2:4].sum(-1,keepdims=True)
    mid[...,2:4] *= total.clip(.101,.999)/total
    rate = np.clip(p[...,5:]/np.maximum(p[...,2:3],.045),0.,3.)
    def at(s):
        oxygen = np.minimum(mid[...,2:3]*np.exp(s*rate),mid[...,2:4].sum(-1,keepdims=True))
        return mid+(mid[...,2:3]-oxygen)*direction
    return np.concatenate([at(.5),at(-.5)]).clip(0,1)
