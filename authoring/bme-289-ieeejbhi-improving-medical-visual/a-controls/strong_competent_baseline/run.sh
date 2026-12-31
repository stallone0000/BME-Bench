#!/bin/bash
set -euo pipefail
cd /workspace
sed -i '/^# === extension ===/q' encoder.py
sed -i '/^# === extension ===/q' alignment.py
cat > calibration.py <<'PY'
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment


_blas = threadpool_limits(limits=1, user_api="blas")
Y, X = np.mgrid[:64,:64]


def design(f):
    x, y, w, h, t, a = f.T
    x, y, z = (x-31.5)/18, (y-31.5)/20, (a-.09)/.03
    side = np.sign(x)
    ecc = (w-h)/(w+h)
    u,v = ecc*np.cos(2*t),ecc*np.sin(2*t)
    return np.column_stack([np.ones(len(f)), x, y, side, x*y, x*x, y*y,
                            z, x*z, y*z, side*y, side*x*x, np.tanh(x*3)-side, u,v,side*u,side*v,side*z])


def local(f, radius):
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2,-1)
    x, y = np.rint(f[:,:2]).astype(int).T
    return np.clip(x[:,None]+dx,0,63), np.clip(y[:,None]+dy,0,63)


def template(p, x, y, gradient=False):
    mx,my,w,h,t,a = p.T[:,:,None]
    c,s = np.cos(t), np.sin(t)
    dx,dy = x-mx,y-my
    r,b = (c*dx+s*dy)/w,(c*dy-s*dx)/h
    g = np.exp(-.5*(r*r+b*b))
    val = a*g
    if not gradient:
        return val
    return val, np.stack([val*(c*r/w-s*b/h), val*(s*r/w+c*b/h),
                          val*r*r/w, val*b*b/h, val*r*b*(w/h-h/w),g],1)


def render(p):
    return template(p.reshape(-1,6), X.reshape(1,-1), Y.reshape(1,-1)).reshape(-1,4,64,64)


def step(J, err, weight, damp, delta):
    H = (J*weight[:,None]) @ J.transpose(0,2,1) + np.eye(6)*damp[:,None]
    b = np.einsum('nki,ni->nk',J,err*weight)-damp*delta
    return np.linalg.solve(H,b[...,None])[...,0]


def regress(A, d, scale, penalty):
    d = d.reshape(len(A),-1)
    weight = np.ones((len(A),1))
    for _ in range(6):
        coef = np.linalg.solve((A*weight).T@A+np.diag(penalty),(A*weight).T@d)
        weight = 1/(1+np.mean(((A@coef-d)/scale)**2,1,keepdims=True)/5)
    return coef


def train(images, reports):
    # Obtain correspondences by whole-study assignment, then separate
    # overlapping components by residual fitting in native coordinates.
    f = reports.reshape(-1,6).astype(float)
    A = design(f)
    penalty = [.01,.05,.05,.05,.1,.1,.1,.05,.1,.1,.5,.3,.12,.05,.05,.05,.05,.15]
    smooth = gaussian_filter(images,(0,.75,.75))
    peaks = (smooth==maximum_filter(smooth,(1,5,5))) & (smooth>.018)
    mu = f[:,:2].copy()
    for it in range(4):
        loc = np.full_like(mu,np.nan)
        for i,mask in enumerate(peaks):
            y,x = np.where(mask)
            centers = np.column_stack([x,y])
            idx = slice(4*i,4*i+4)
            cost = ((mu[idx,None]-centers)**2).sum(2)
            cost += 22*(np.log(smooth[i,y,x]/f[idx,5,None])+.12)**2
            l,r = linear_sum_assignment(cost)
            loc[4*i+l] = centers[r]
        ok = np.isfinite(loc[:,0])
        coef = regress(A[ok],(loc-f[:,:2])[ok],1.,penalty)
        mu = f[:,:2]+A@coef
    p = f.copy()
    p[:,:2] = mu
    x,y = local(p,9)
    idx = np.arange(len(p))[:,None]//4
    target = images[idx,y,x]
    prior = p.copy()
    span = np.array([1.,1.,.6,.45,.28,.035])
    for _ in range(7):
        g,J = template(p,x,y,True)
        err = target-g
        for k in (1,2,3):
            err -= template(np.roll(p.reshape(-1,4,6),k,axis=1).reshape(-1,6),x,y)
        update = step(J,err,1/np.sqrt(1+(err/.022)**2),(.006/span)**2, p-prior)
        p += .85*np.clip(update,-span,span)
        p[:,2:4] = p[:,2:4].clip(.6,7)
        p[:,5] = p[:,5].clip(.015,.25)
    coef = regress(A,p[:,:2]-f[:,:2],.38,penalty)
    gain = regress(A,np.log(p[:,5]/f[:,5]),.06,np.array(penalty)*8)
    # Model changes of the log axes and principal direction, modulo pi.
    d = p[:,2:5]-f[:,2:5]
    d[:,:2] = np.log(p[:,2:4]/f[:,2:4])
    d[:,2] = (d[:,2]+np.pi/2)%np.pi-np.pi/2
    B = shape_basis(f)
    shape = regress(B,d,[.06,.06,.095],[.05]+[1.]*(B.shape[1]-1))
    return coef,gain,shape


def shape_basis(f):
    A = design(f)
    c,s = np.cos(2*f[:,4]), np.sin(2*f[:,4])
    return np.column_stack([A[:, :7],A[:,12],A[:,7], A[:,:4]*c[:,None], A[:,:4]*s[:,None]])


def predict(reports, model):
    coef,gain,shape = model
    f = reports.reshape(-1,6).astype(float)
    A,B = design(f),shape_basis(f)
    f[:,:2] = (f[:,:2]+A@coef).clip(2,61)
    f[:,5] *= np.exp((A@gain).ravel().clip(-.5,.4))
    d = B@shape
    f[:,2:4] *= np.exp(d[:,:2].clip(-.4,.4))
    f[:,4] += d[:,2].clip(-.35,.35)
    return f.reshape(reports.shape)


def high(z):
    return z-gaussian_filter(z,(0,4.,4.))


def candidates():
    # Discrete pairs of exposure locations relative to the reference.
    a,b = np.mgrid[-8:9,-8:9].reshape(2,-1)
    valid = ((a>0)|((a==0)&(b>0))) & (np.hypot(a,b)>=4.9) & (np.hypot(a,b)<=7.75)
    d = np.stack((a[valid],b[valid]),1)
    x = np.mgrid[-12:13,-12:13].reshape(2,-1).T
    u = np.repeat(x,len(d),axis=0)
    v = u+np.tile(d,(len(x),1))
    c = (u+v)/2
    r = np.linalg.norm(c,axis=1)
    along = abs(np.sum((v-u)*c,1))/np.linalg.norm(v-u,axis=1)
    ok = (along<.73*r)&(r>=3.9)&(r<=8.2)
    return u[ok],v[ok],c[ok],r[ok]


def index(x):
    return (x[...,1]%64)*64 + x[...,0]%64


U,V,C,RAD = candidates()
IU,IV,ID = map(index,(U,V,U-V))


def separate(images, anchor):
    # Profile out signed prior energy, then cluster on the remaining
    # matched-filter surfaces, retaining the two lobes of each pulse pair.
    ref = np.fft.rfft2(high(render(anchor).sum(1)))
    obs = np.fft.rfft2(high(images.astype(float)))
    ac = np.fft.irfft2(ref*ref.conj()).reshape(len(images),-1)
    cross = np.fft.irfft2(obs*ref.conj()).reshape(len(images),-1)/ac[:,:1]
    ac /= ac[:,:1]
    diff = cross-ac*cross[:,:1]
    def surface(mask):
        a = ac[mask].mean(0)
        d = diff[mask].mean(0)
        norm = 2+2*a[ID]-(a[IU]+a[IV])**2
        return (d[IU]+d[IV])/np.sqrt(norm.clip(.25))
    def score(ix):
        h = ac[:,IU[ix]]+ac[:,IV[ix]]
        power = (2+2*ac[:,ID[ix]]-h*h).clip(.25)
        val = diff[:,IU[ix]]+diff[:,IV[ix]]
        gain = 2*val/power
        ghost = cross[:,0]-.5*h*gain
        return val/np.sqrt(power),gain,ghost

    s = surface(slice(None))
    i = np.argmax(s)
    j = np.argmax(np.where(C@C[i]<-.72*RAD*RAD[i],s,-np.inf))
    for _ in range(3):
        margin = score(i)[0]-score(j)[0]
        left = margin>0
        if min(left.sum(),(~left).sum())<max(1,len(left)//5):
            left = np.argsort(np.argsort(-margin))<len(left)//2
        if not left.all() and left.any():
            i,j = (np.argmax(surface(mask)) for mask in (left,~left))
    out = anchor.copy()
    stroke = np.zeros_like(anchor[...,:2])
    gains = np.ones(len(out))
    ghosts = np.zeros(len(out))
    parts = [(i,left),(j,~left)]
    strengths = [score(k)[1][m].mean() if m.any() else 0 for k,m in parts]
    for group,(k,mask) in enumerate(parts):
        if not mask.any():
            continue
        _,amp,b = score(k)
        ghosts[mask] = np.median(b[mask])
        gains[mask] = .79 if group==np.argmin(strengths) else 1.21
        stroke[mask] = (U[k]-V[k])*.5
        # Conditional translation from the local correlation surface.
        offsets = np.mgrid[-2:3,-2:3].reshape(2,-1).T
        l,r = index(U[k]+offsets),index(V[k]+offsets)
        h = ac[:,l]+ac[:,r]
        val = (diff[:,l]+diff[:,r]) / np.sqrt((2+2*ac[:,ID[k],None]-h*h).clip(.25))
        logits = 14*val/np.maximum(.32,val.max(1,keepdims=True))-.38*np.sum(offsets**2,1)
        p = np.exp(logits-logits.max(1,keepdims=True))
        drift = (p@offsets)/p.sum(1,keepdims=True)
        out[mask,:,:2] += C[k]+drift[mask,None]
    out[...,:2] = out[...,:2].clip(3.6,59.4)
    return out,ghosts,gains,stroke.reshape(-1,2)

_cache = None

def calibrate(images,reports):
    global _cache
    if _cache is None or not (np.array_equal(images,_cache[0]) and np.array_equal(reports,_cache[1])):
        _cache = (images.copy(),reports.copy(),train(images,reports))
    return _cache[2]

PY
cat >>alignment.py <<'PY'
from calibration import calibrate, predict, render

def forecast(cal_images,cal_reports,reports):
    f = predict(reports,calibrate(cal_images,cal_reports))
    return render(f).sum(1).clip(0,.8)
PY
cat >>encoder.py <<'PY'
import numpy as np
from scipy.special import expit
from calibration import calibrate, predict, render, separate
def encode(f, prob):
    # Factor each log elliptical footprint against the detector coordinate basis.
    n = len(f)
    y, x = np.mgrid[:64, :64].reshape(2, -1) - 31.5
    k = np.stack([x * x, y * y, 2 * x * y, x, y, x * 0, y * 0, x * 0], -1)
    x, y, w, h, t, a = np.moveaxis(f, -1, 0)
    x = x - 31.5
    y = y - 31.5
    c, s = np.cos(t), np.sin(t)
    i, j = 1 / w**2, 1 / h**2
    xx = c * c * i + s * s * j
    yy = s * s * i + c * c * j
    xy = c * s * (i - j)
    q = np.stack(
        [
            -0.5 * xx,
            -0.5 * yy,
            -0.5 * xy,
            xx * x + xy * y,
            yy * y + xy * x,
            x * 0,
            y * 0,
            x * 0,
        ],
        -1,
    )

    f[...,5] = f[...,5].clip(0,.32)
    mass = render(f).sum((2,3)).clip(0,30)
    words = np.broadcast_to(np.eye(4,8),(n,4,8)).copy()
    visual = np.zeros((n,5,8))
    visual[:,:4,:4] = 3*np.eye(4)
    prob = prob.clip(1e-5,1-1e-5)
    visual[:,4,:4] = 3 - .1*np.log(prob/(1-prob))
    order = np.argsort(x,axis=1)
    batch = np.arange(n)[:,None]
    visual[:,:4] = visual[batch,order]
    return (q[batch,order]*np.sqrt(8), np.broadcast_to(k,(n,4096,8)).copy(),
            mass[batch,order], words, visual)

from calibration import template


def recover(images, current, ref, coefficient, gain, stroke):
    groups = gain.copy()
    gain = np.repeat(gain,4)
    coefficient = np.repeat(coefficient,4)
    sx,sy = stroke.T[:,:,None]
    # A local nuisance subspace for broad background, gradient and curvature.
    live = current.reshape(-1,6).copy()
    old = ref.reshape(-1,6).copy()
    live[:,5] *= gain
    old[:,5] *= np.sign(coefficient)*np.maximum(.22,abs(coefficient)/.75)
    prior = np.column_stack([live,old])
    p = prior.copy()
    length = 23
    origin = (np.rint(live[:,:2]).astype(int)-11).clip(0,64-length)
    dy,dx = np.mgrid[:length,:length].reshape(2,-1)
    x,y = dx+origin[:,:1],dy+origin[:,1:2]
    studies = np.arange(len(p))[:,None]//4
    signal = images[studies,y,x].astype(float)
    base = np.cos(np.pi*(np.arange(length)[:,None]+.5)*np.arange(4)/length)
    U = np.linalg.qr(np.stack([base[dx,i]*base[dy,j]
                              for i in range(4) for j in range(4-i)],1))[0]

    def residual(z):
        return z-(z@U)@U.T

    scales = np.ones_like(p)*[1.06,1.06,.125,.125,.135,.19,.45,.45,.065,.065,.085,.16]
    cols = [2,3,5,8,9,11]
    scales[:,cols] *= abs(prior[:,cols])
    scales[:,5] = scales[:,5].clip(.012)
    scales[:,11] = scales[:,11].clip(.004)
    prob = np.full(len(p),.65)
    for it in range(7):
        if it in (0,3,6):
            # Conditional residuals after accounting for all competing rows.
            maps = render(p[:,:6])*prob.reshape(-1,4,1,1) + render(p[:,6:])
            others = (maps.sum(1,keepdims=True)-maps).reshape(-1,64,64)
            data = residual(signal-others[np.arange(len(p))[:,None],y,x])
        curr,J = template(p[:,:6],x,y,True)
        past,K = template(p[:,6:],x,y,True)
        J = residual(np.concatenate([J,K],axis=1))
        curr,past = residual(curr),residual(past)
        e = data-curr-past
        sig = (1.48*np.median(abs(e),axis=1)).clip(.009,.035)
        wt = 1/np.sqrt(1+(e/(2*sig[:,None]))**2)
        # Shrink the reference to its archive prediction. Initially permit
        # broad amplitude deviations to cover both hypotheses for the live row.
        damping = (2.*sig[:,None]/scales)**2
        damping[:,5] *= .015 if it < 5 else .025
        damping[:,11] *= .012 if it < 5 else .035
        H = (J*wt[:,None])@J.transpose(0,2,1) + np.eye(12)*damping[:,None]
        b = np.einsum('nki,ni->nk',J,e*wt) - damping*(p-prior)
        delta = np.linalg.solve(H,b[...,None])[...,0]
        limit = scales*1.35
        limit[:,5] *= 4
        p += .91*np.clip(delta,-limit,limit)
        live_amp = p[:,5].copy()
        old_amp = p[:,11].copy()
        p = prior+np.clip(p-prior,-3.5*scales,3.5*scales)
        p[:,11] = np.sign(old[:,5])*np.clip(old_amp*np.sign(old[:,5]),0,.3)
        p[:,5] = live_amp.clip(.001,.38)
        p[:,[2,3,8,9]] = p[:,[2,3,8,9]].clip(.56,8)
        amp = p[:,5]/live[:,5]
        z = ((p-prior)/scales)[:,:5]
        # Current support depends on compatibility with the expected
        # displacement and the significance of the fitted amplitude.
        deviation = np.sum(z*z,axis=1)
        prob = expit(10*(amp-.49)-.21*deviation)
    # Apply amplitude shrinkage conditional on presence, preserving
    # uncertainty in the support weights of low signal observations.
    peak = p[:,5]
    var = (2*sig)**2 / np.sum(J[:,5]**2*wt,axis=1).clip(.1)
    prior_var = (.21*live[:,5])**2
    p[:,5] = live[:,5] + (peak-live[:,5])*prior_var/(prior_var+var)
    # Partial pooling of gain estimates across well localized opacities.
    for group in np.unique(groups):
        ix = gain==group
        use = (prob>.76)&(amp<1.65)&ix
        if use.sum()>8:
            gain[ix] *= (1+.6*(np.median(amp[use])-1)).clip(.91,1.09)
    p[:,5] /= gain
    return p[:,:6].reshape(current.shape),prob.reshape(current.shape[:2])


def propose(cal_images,cal_reports,images,reports):
    prior = predict(reports,calibrate(cal_images,cal_reports))
    current,ghost,gain,stroke = separate(images,prior)
    # Match the zeroth, first and second moments of each moving component.
    f = current.reshape(-1,6)
    c,s = np.cos(f[:,4]),np.sin(f[:,4])
    rot = np.stack([c,-s,s,c],1).reshape(-1,2,2)
    axes = rot*f[:,None,2:4]
    cov = axes@axes.transpose(0,2,1)+stroke[:,:,None]*stroke[:,None,:]
    var,vec = np.linalg.eigh(cov)
    broadened = f.copy()
    broadened[:,2:4] = np.sqrt(var[:,::-1])
    broadened[:,4] = np.arctan2(vec[:,1,1],vec[:,0,1])
    ratio = f[:,2:4].prod(1)/broadened[:,2:4].prod(1)
    broadened[:,5] *= ratio
    fit,prob = recover(images,broadened.reshape(current.shape),prior,ghost,gain,stroke)
    # Conserve signal and shrink uncertain deconvolved shapes toward calibration.
    fit = fit.reshape(-1,6)
    f[:,:2] = fit[:,:2]
    f[:,2:4] *= (fit[:,2:4]/broadened[:,2:4])**.4
    f[:,5] = fit[:,5]*fit[:,2:4].prod(1)/f[:,2:4].prod(1)
    return encode(f.reshape(current.shape),prob)

PY
