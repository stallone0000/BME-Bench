import numpy as np

from core.preprocessing import weight_from_aif
from models.models_windkessel import windkessel_outflow_from_r_tau
from models.models_tracer import tracer_update


### Fit one ROI tracer curve with Windkessel outflow and a tracer update model
def fit_roi_curve(
    c_obs,
    cart_norm,
    t,
    dt,
    f_prior,
    v_prior,
    cin_prior,
    lambda_f,
    lambda_v,
    lambda_in,
    tau_cap_seconds,
    r_max,
    q_floor_ratio,
    reg_lambda_logr,
    p0,
):
    w = weight_from_aif(cart_norm)

    t_end = float(t[int(np.subtract(t.size, 1))]) if int(t.size) >= 2 else float(dt)
    tau_min = float(max(float(dt), 0.001))
    tau_max = float(min(float(tau_cap_seconds), 0.98 * t_end))
    if not (tau_max > tau_min):
        tau_max = float(tau_min + 20.0 * float(dt))

    eps = 1.0 / 1e12

    f0 = float(f_prior)
    v0 = float(v_prior)
    cin0 = float(cin_prior)

    if (not np.isfinite(f0)) or f0 <= 0.0:
        f0 = 1.0 / 1e6
    if (not np.isfinite(v0)) or v0 <= 0.0:
        v0 = 1.0 / 1e6
    if (not np.isfinite(cin0)) or cin0 <= 0.0:
        cin0 = 1.0 / 1e6

    r0 = 1.0
    log_r0 = float(np.log(r0))

    ### Compute weighted normalized MSE and return simulated series
    def data_mse(r, tau, v, f_in, cin_bar):
        q_out = windkessel_outflow_from_r_tau(t, f_in, r, tau, p0)
        if np.any(np.logical_not(np.isfinite(q_out))):
            return 1e9, None, None

        c_in_t = cin_bar * cart_norm
        c_fit = tracer_update(q_out, c_in_t, v, f_in, dt, q_floor_ratio=q_floor_ratio)

        diff = np.subtract(c_fit, c_obs)
        num = float(np.mean(np.multiply(w, np.multiply(diff, diff))))
        den = float(np.mean(np.multiply(w, np.multiply(c_obs, c_obs))) + eps)
        return float(num / den), q_out, c_fit

    log_f0 = float(np.log(f0))
    log_v0 = float(np.log(v0))
    log_cin0 = float(np.log(cin0))

    ### Loss in log space with quadratic regularization around priors
    def loss(theta):
        log_r = float(theta[0])
        log_tau = float(theta[1])
        log_v = float(theta[2])
        log_f = float(theta[3])
        log_cin = float(theta[4])

        r = float(np.exp(log_r))
        tau = float(np.exp(log_tau))
        v = float(np.exp(log_v))
        f_in = float(np.exp(log_f))
        cin_bar = float(np.exp(log_cin))

        val, _, _ = data_mse(r, tau, v, f_in, cin_bar)

        d_r = float(np.subtract(log_r, log_r0))
        reg_r = float(reg_lambda_logr) * d_r * d_r

        d_f = float(np.subtract(log_f, log_f0))
        d_v = float(np.subtract(log_v, log_v0))
        d_cin = float(np.subtract(log_cin, log_cin0))

        reg = float(lambda_f) * d_f * d_f + float(lambda_v) * d_v * d_v + float(lambda_in) * d_cin * d_cin
        return float(val + reg_r + reg)

    tau0 = float(max(min(0.30 * t_end, tau_max), tau_min))
    theta0 = np.array([log_r0, np.log(tau0), log_v0, log_f0, log_cin0], dtype=np.float64)

    r_lo = 1.0 / 1e10
    r_hi = float(r_max)
    if r_hi <= r_lo:
        r_hi = float(r_lo * 10.0)

    tau_lo = float(tau_min)
    tau_hi = float(tau_max)
    if tau_hi <= tau_lo:
        tau_hi = float(tau_lo + 10.0 * float(dt))

    f_lo = float(max(f0 * 0.20, 1.0 / 1e6))
    f_hi = float(max(f0 * 5.00, f_lo * 1.10))

    v_lo = float(max(v0 * 0.20, 1.0 / 1e6))
    v_hi = float(max(v0 * 5.00, v_lo * 1.10))

    cin_lo = float(max(cin0 * 0.10, 1.0 / 1e6))
    cin_hi = float(max(cin0 * 10.0, cin_lo * 1.10))

    bounds = (
        (np.log(r_lo), np.log(r_hi)),
        (np.log(tau_lo), np.log(tau_hi)),
        (np.log(v_lo), np.log(v_hi)),
        (np.log(f_lo), np.log(f_hi)),
        (np.log(cin_lo), np.log(cin_hi)),
    )

    from scipy.optimize import minimize
    res = minimize(loss, theta0, method="Powell", bounds=bounds)

    r = float(np.exp(res.x[0]))
    tau = float(np.exp(res.x[1]))
    v = float(np.exp(res.x[2]))
    f_in = float(np.exp(res.x[3]))
    cin_bar = float(np.exp(res.x[4]))

    val, q_out, c_fit = data_mse(r, tau, v, f_in, cin_bar)

    ok = bool(res.success) and (q_out is not None) and np.all(np.isfinite(q_out)) and (c_fit is not None) and np.all(np.isfinite(c_fit))

    return {
        "R": r,
        "tau": tau,
        "C_wk": float(tau / r),
        "V": v,
        "F": f_in,
        "Cin_bar": cin_bar,
        "loss": float(val),
        "success": bool(ok),
        "message": str(res.message),
        "Q_out": q_out.astype(np.float64) if q_out is not None else None,
        "C_fit": c_fit.astype(np.float64) if c_fit is not None else None,
    }




def _response(x, arterial, data):
    """Analytic sensitivities of both passages to the local state variables."""
    T = arterial.shape[1]
    idx = np.arange(T)
    dt = float(data['dt'])
    b = np.arange(len(arterial))[:,None,None]
    logm, logt, loga, d, share, h = [v[...,None] for v in np.moveaxis(x[...,:6],-1,0)]
    def shift(lag):
        k = np.ceil(lag).astype(int)
        j = idx-k
        a = arterial[b, j.clip(0,T-1)]
        delta = arterial[b, (j+1).clip(0,T-1)]-a
        return a+(k-lag)*delta, -delta
    u, du = shift(d)
    v, dv = shift(d+data['lag'][...,None])
    src = np.stack([u+share*(v-u), du+share*(dv-du), v-u],2)
    src *= np.exp(loga)[...,None]
    inv = dt*np.exp(-logm)
    z = idx*dt*np.exp(-logt)
    E = np.exp(-z)
    pred, jac = [], []
    for k,ratio in enumerate(data['reset'][:2]):
        raw = 1+(ratio-1)*E
        # Only tracer transport uses the floor. Its log-tau sensitivity
        # vanishes while the effective discharge is clamped.
        g = np.maximum(raw, .02)
        dg = np.where(raw > .02, (raw-1)*z, 0.)
        kd = inv*g
        a = np.exp(-kd)
        drive = (1-a)/g
        # causal integration of all three sources with the same transition
        decay = np.cumprod(a,axis=-1)
        def integrate(rhs):
            out = np.empty_like(rhs)
            out[...,0] = 0
            out[...,1:] = (decay[:,:,None]*np.cumsum(rhs/decay[:,:,None],axis=-1))[...,:-1]
            return out
        ct = integrate(src*drive[:,:,None])
        c = ct[:,:,0]
        common = a*(c-src[:,:,0]/g)
        partial = integrate(np.stack([common*kd, -dg*(inv*common+src[:,:,0]*drive/g)],2))
        mixed = ct*(1-h[:,:,None])+src*h[:,:,None]
        jac_k = np.zeros((*x.shape,T))
        jac_k[:,:,:2] = partial*(1-h[:,:,None])
        jac_k[:,:,2:5] = mixed
        jac_k[:,:,5] = src[:,:,0]-c
        jac_k[:,:,6+2*k] = 1
        jac_k[:,:,7+2*k] = np.linspace(-1,1,T)
        pred.append(mixed[:,:,0]+x[:,:,6+2*k,None]+x[:,:,7+2*k,None]*np.linspace(-1,1,T))
        jac.append(jac_k)
    return np.concatenate(pred,-1), np.concatenate(jac,-1)


def _anchors(data):
    F,V,d,s = np.moveaxis(data['prior'],-1,0)
    center = np.zeros((*F.shape,10))
    center[...,:6] = np.stack([np.log(60*V/F),np.log(12.)+0*F,0*F,d,s,.12+0*F],2)
    dev = np.array([np.hypot(.23,.08),.35,.13,.85,.19,.069,.016,.013,.016,.013])
    return center, dev


def _bounds(x):
    return np.clip(x,[.87,1.38,-.55,.02,.01,.005,-.1,-.08,-.1,-.08],
                     [2.85,3.28,.52,5.6,.91,.26,.1,.08,.1,.08])


def _unpack(x,data):
    F,V = np.moveaxis(data['prior'][...,:2],-1,0)
    m,tau,amp = np.moveaxis(np.exp(x[...,:3]),-1,0)
    f = F*(60*V/F/m)**(.23**2/(.23**2+.08**2))
    # Project along the fitted V/F ray. The fitted transit range always
    # intersects the feasible box. Clip V again for endpoint roundoff.
    f = np.clip(f, np.maximum(3., 60*.18/m), np.minimum(140., 60*13/m))
    v = np.clip(m*f/60, .18, 13.)
    d, share, h = np.moveaxis(x[...,3:6], -1, 0)
    return np.stack([f, v, tau.clip(2,40), amp.clip(.25,2.5),
                     d.clip(0,7), share.clip(0,1), h.clip(0,.4)], -1)


def _spatial(data):
    y = data['scan']
    B,R = y.shape[:2]
    L,U = np.moveaxis(data['psf'].reshape(B,R,-1,2),-1,0)
    return y.reshape(B,R,-1), (L,1-L-U,U)


def _project(x, psf):
    l,c,u = psf
    return l*np.roll(x,1,1)+c*x+u*np.roll(x,-1,1)


def _normal(w, res, psf):
    # Three nonzero block diagonals of the spatial information matrix
    l,c,u = psf
    def up(x):
        return np.roll(x,1,1)
    def down(x):
        return np.roll(x,-1,1)
    z = w*res
    return (c*z+up(u*z)+down(l*z),
            c*c*w+up(u*u*w)+down(l*l*w),
            c*u*w+down(c*l*w), down(l*u*w))


def _linear(J,rhs,diag,off1,off2,prior,reg,damping,psf,valid,reject):
    from scipy.linalg import solveh_banded
    B,R,K,N = J.shape
    H = (J*diag[:,:,None]) @ J.swapaxes(-1,-2)
    # Eliminate one nuisance intercept per detector and motion interval.
    # Accumulate the rank-one corrections in the same spatial bands.
    if reject is not None:
        left,mid,right = psf
        scale = np.sqrt(reject/valid.reshape(B,R,-1,3).sum(-1).clip(1))
        def reduced(weight, offset=0):
            coeff = ((valid*weight).reshape(B,R,-1,3)*scale[...,None])
            if offset:
                coeff = np.roll(coeff,-offset,1)
            out = np.einsum('brkti,brti->brkt',J.reshape(B,R,K,-1,3),coeff)
            return np.roll(out,offset,1) if offset else out
        center = reduced(mid)
        prev = reduced(left,1)
        following = reduced(right,-1)
        def gram(a,b):
            return a@b.swapaxes(-1,-2)
        H -= gram(center,center)+np.roll(gram(prev,prev),-1,1)+np.roll(gram(following,following),1,1)
    d = np.arange(K)
    H[:,:,d,d] += reg+damping*H[:,:,d,d]
    b = (J@rhs[...,None])[...,0]+reg*prior
    band = np.zeros((3*K,K*R*B))
    for offset,wt in enumerate((None,off1,off2)):
        m = R-offset
        if offset:
            H = (J[:,offset:]*wt[:,:m,None])@J[:,:m].swapaxes(-1,-2)
        if offset and reject is not None:
            if offset==1:
                H -= gram(following[:,:m],center[:,:m])+gram(center[:,1:],prev[:,1:])
            else:
                H -= gram(following[:,1:-1],prev[:,1:-1])
        row,col = np.tril_indices(K) if not offset else np.indices((K,K)).reshape(2,-1)
        view = band.reshape(3*K,B,R,K)
        view[offset*K+row-col,:,:m,col] = H[:,:,row,col].transpose(2,0,1)
    return solveh_banded(band,b.ravel(),lower=True,check_finite=False).reshape(b.shape)


def fit_scan(data, arterial):
    y, psf = _spatial(data)
    sd = float(data['sigma'])
    center,dev = _anchors(data)
    x = _bounds(center.copy())
    # A motion offset changes a block mean but preserves its internal
    # contrasts. Shrink that mean in the residual and apply the matching
    # projection to the normal matrix. Each run has complete blocks.
    for j,scale in enumerate([12,8,5,3.5,2.6,1.8,1.2,1,1,1]):
        pred,J = _response(x,arterial,data)
        e = y-_project(pred,psf)
        r = np.nan_to_num(e)
        valid = np.isfinite(e)
        if j < 4:
            # Broad pointwise fit before separating motion from timing.
            reject = None
            w = valid/(1+(r/(3.6*max(sd,.001)*scale))**4)
        else:
            blocks = r.reshape(*r.shape[:2],-1,3)
            counts = valid.reshape(blocks.shape).sum(-1).clip(1)
            mean = blocks.sum(-1)/counts
            cutoff = max(.007, 2.0*sd*scale)
            reject = 1-1/(1+(mean/cutoff)**6)
            w = valid.astype(float)
            r -= (mean*reject).repeat(3,-1)
        if j in (5,7,8):
            # One smooth cycle across each strip. Robustly fit a low spatial
            # frequency component about the scanner's shared blood fraction.
            frac = x[...,5]
            pos = np.arange(frac.shape[1])
            global_h = np.median(frac)
            fields = np.stack([np.sin(2*np.pi*pos/len(pos)),np.cos(2*np.pi*pos/len(pos))],axis=1)
            avg = global_h
            for _ in range(3):
                residual = np.clip(frac-avg,-.026,.026)
                avg = global_h + (avg-global_h+residual) @ fields @ np.linalg.pinv(fields)
            center[...,5] = avg
            dev[5] = .012 if j==5 else .006
            if j>=8:
                center[...,1] = np.median(x[...,1])
                dev[1] = .25
        reg = (sd*scale/dev)**2
        step = _linear(J,*_normal(w,r,psf),center-x,reg,.022*max(0,1-j/6),psf,valid,reject)
        x = _bounds(x+step)
    return _unpack(x,data)
