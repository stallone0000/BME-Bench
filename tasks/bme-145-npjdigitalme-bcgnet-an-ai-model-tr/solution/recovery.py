import numpy as np
from scipy import signal, ndimage, fft, interpolate, linalg


def filt(x, band, kind, fs, order=5):
    sos = signal.butter(order, band, kind, fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x)


def interp_preload(preload, n):
    t_obs = np.arange(len(preload), dtype=float) * 125.0
    t_hi = np.minimum(np.arange(n, dtype=float), t_obs[-1])
    if len(preload) >= 2:
        p = interpolate.PchipInterpolator(t_obs, preload.astype(float))(t_hi)
    else:
        p = np.full(n, float(preload[0]), dtype=float)
    return np.clip(p, 0.5, 1.5)


def unmix(pad, witness, preload):
    # Identify the sparse preload-affine transmission path above breath and J energy.
    n = len(pad)
    p = interp_preload(preload, n)
    p0 = float(np.mean(p))
    lc = p - p0
    s_l = float(np.std(p))
    hp = filt(witness, 26, 'high', 500)
    if float(np.max(np.abs(hp))) < 1e-12:
        return pad / p, p
    y = filt(pad, 26, 'high', 500)

    def lagged(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x, (20, 0)), 21)[:, ::-1]

    design = lagged(hp)
    scale_l = max(s_l, 0.1)
    u = lc / scale_l
    a = np.column_stack((design, design * u[:, None]))
    gram = a.T @ a
    rhs = a.T @ y
    gram_reg = gram + 0.05 * np.eye(42)
    beta_s = np.linalg.solve(gram_reg, rhs)

    # Select resolved taps using a noise-scaled 2-DOF Wald test plus preload-range gain floor.
    r0 = y - a @ beta_s
    sigma_r = max(1e-4, float(np.median(np.abs(r0))) * 1.4826)
    cov = (sigma_r * sigma_r) * np.linalg.inv(gram_reg)
    c0 = beta_s[:21]
    c1 = beta_s[21:] / scale_l
    gain_norm = np.hypot(c0, max(s_l, 0.35) * c1)
    wald = np.empty(21, dtype=float)
    for k in range(21):
        idx = (k, k + 21)
        b_k = beta_s[list(idx)]
        cov_k = cov[np.ix_(idx, idx)]
        wald[k] = float(b_k @ np.linalg.solve(cov_k + 1e-12 * np.eye(2), b_k))

    ids = np.flatnonzero((gain_norm > 0.03) & (wald > 36.0))
    if len(ids) == 0:
        return pad / p, p

    keep = np.r_[ids, ids + 21]
    sub = a[:, keep].copy(order='C')
    beta_k = beta_s[keep]
    for _ in range(2):
        residual = y - sub @ beta_k
        scale = max(0.015, float(np.median(np.abs(residual))) * 1.4826)
        wt = 1.0 / np.maximum(1.0, np.abs(residual) / (2.0 * scale))
        lhs = (sub.T * wt) @ sub
        beta_k = np.linalg.solve(lhs + 0.002 * np.eye(len(keep)), sub.T @ (wt * y))

    raw = lagged(witness)[:, ids].copy()
    fixed, moving_s = np.split(beta_k, 2)
    moving = moving_s / scale_l
    return (pad - (raw @ fixed + lc * (raw @ moving))) / p, p


def cardiac_wave(x):
    # Suppress the respiratory and room modes, preserving the entire complex.
    c = filt(x, [1.7,26], 'band', 500, 4)
    pk, _ = signal.find_peaks(c, distance=205, height=.37*np.quantile(c,.987))
    pk = pk[(pk>110)&(pk<len(x)-179)]
    grid = np.arange(-95,175)
    chunks = x[grid[None,:]+pk[:,None]]
    # Local background regression from quiet flanks.
    bases = np.stack((np.ones_like(grid),grid/100,(grid/100)**2),axis=-1)
    valid = (grid < -62)|(grid>111)
    chunks -= (chunks[:,valid]@np.linalg.pinv(bases[valid]).T)@bases.T
    chunks = filt(chunks, 26, 'low', 500, 5)
    # Align with a robust within-record pulse prototype.
    tpl = np.median(chunks,axis=0)
    tpl -= tpl.mean()
    corr = signal.correlate(c,tpl,mode='valid',method='fft')
    offsets = pk[:,None]+np.arange(-104,-85)
    offsets = np.clip(offsets,0,len(corr)-1)
    k = offsets[np.arange(len(pk)),np.argmax(corr[offsets],axis=1)]
    k = np.clip(k,1,len(corr)-2)
    delta = .5*(corr[k+1]-corr[k-1])/np.maximum(1.e-9,2*corr[k]-corr[k-1]-corr[k+1])
    j = k+95+np.clip(delta,-.5,.5)
    loc = j[:,None]+grid
    chunks = np.interp(loc,np.arange(len(x)),x)
    # Remove slow pressure terms and project on the repeatable morphology.
    chunks -= (chunks[:,valid]@np.linalg.pinv(bases[valid]).T)@bases.T
    chunks = filt(chunks, 30,'low',500,5)
    tpl = np.median(chunks,axis=0)
    norms = chunks@tpl/(tpl@tpl)
    # Average normalized pulses across neighboring beats.
    normed = chunks/np.maximum(.35,norms[:,None])
    smoothed = ndimage.gaussian_filter1d(normed, 1.65, axis=0)
    reconstructed = (.82*smoothed+.18*normed)*norms[:,None]
    taper = np.interp(grid,[-95,-68,107,132],[0,1,1,0])
    reconstructed *= taper
    out = np.zeros_like(x)
    for i,b in enumerate(j):
        lo,hi = int(b)-94,int(b)+174
        out[lo:hi] += np.interp(np.arange(lo,hi)-b,grid,reconstructed[i])
    return out


def snoring(x, p):
    # Prewhiten in measured force units; estimate time-frequency noise power
    # from the many expirations, with separate tonal and broad components.
    high = filt(x,[32,193],'band',500,6)
    f,t,z = signal.stft(high*p,500,nperseg=100,noverlap=80,nfft=128)
    power = abs(z)**2
    noise = np.maximum(1e-12,np.quantile(power,.32,axis=1,keepdims=True)/.385)
    smooth = ndimage.gaussian_filter(power/noise, (.78,1.6))
    wide = ndimage.gaussian_filter(np.minimum(smooth,3.), (7,1.8))
    prior = np.maximum(0.,smooth-1.45+.7*np.clip(wide-1.3,0,1))
    gain = prior/(1+prior)
    gain[f<32] = 0.
    y = signal.istft(z*gain,500,nperseg=100,noverlap=80,nfft=128)[1]
    return signal.resample_poly(y[:len(x)]/p,4,5)


def refine(x, h, p, witness):
    # Residual mechanical gain at long wavelengths. Resolve it using the
    # witness motion above the respiratory band after removing the beats.
    p0 = float(np.mean(p))
    lc = p - p0
    s_l = max(float(np.std(p)), 0.1)
    slow = signal.resample_poly((x-h)*p,1,25)
    drive = signal.resample_poly(witness.astype(float),1,25)
    y = filt(slow,[1.45,4.6],'band',20)
    a = np.stack([drive, drive*(lc[::25]/s_l)],axis=0)
    a = filt(a,[1.45,4.6],'band',20).T
    keep = slice(60,-60)
    ak, yk = a[keep], y[keep]
    b = np.linalg.solve(ak.T@ak + 1e-3*np.eye(2), ak.T@yk)
    x = x-witness*(b[0]+(lc/s_l)*b[1])/p

    # Re-estimate cardiac force after conditioning on recovered flow.
    bg = filt(signal.resample_poly(x-h,1,25),.89,'low',20,6)
    c = x - np.interp(np.arange(len(x)),np.arange(len(bg))*25,bg)
    pk = signal.find_peaks(h,distance=205,height=.33*np.quantile(h,.987))[0]
    pk = pk[(pk>112)&(pk<len(x)-151)]
    grid = np.arange(-98,145)
    loc = grid[None,:]+pk[:,None]
    initial = np.median(h[loc],axis=0)
    derivative = np.gradient(initial)
    shift = -(h[loc]@derivative)*(initial@initial)/((derivative@derivative)*(h[loc]@initial))
    aligned = loc+shift[:,None]
    data = filt(np.interp(aligned,np.arange(len(x)),c),31,'low',500)
    # Remove residual local offset, then use a low-rank subspace for the
    # aligned complexes. Learn shape modes from the full recording.
    quiet = (grid < -61)|(grid>116)
    data -= data[:,quiet].mean(1,keepdims=True)
    tpl = np.median(data,axis=0)
    w = data@tpl/(tpl@tpl)
    normalized = data/np.maximum(w,.3)[:,None]
    smooth = ndimage.gaussian_filter1d(normalized,1.85,axis=0)
    deriv = np.gradient(tpl)
    q = (data@deriv)/(deriv@deriv)
    smooth += np.outer(q/np.maximum(.3,w)-smooth@deriv/(deriv@deriv),deriv)
    modes = np.linalg.eigh(smooth.T@smooth)[1][:,-3:]
    fitted = ((smooth*w[:,None])@modes)@modes.T
    fitted *= np.interp(grid,[-98,-62,109,135],[0,1,1,0])
    h = np.zeros_like(x)
    for index, row, delta in zip(loc, fitted, shift):
        h[index] = np.interp(grid-delta,grid,row)
    return x,h


def separate_flow_drift(raw, p4):
    # Jointly solve raw ~= drift + p4 * flow at 4 Hz via regularized linear
    # least squares over a <0.06 Hz drift basis and a [0.065, 0.82] Hz flow basis.
    m = len(raw)
    fs = 4.0
    T = m / fs
    t = np.arange(m, dtype=float) / fs
    L = 1.2 * T

    u_lin = (t - 0.5 * T) / max(0.5 * T, 1.0)
    kd_max = int(np.floor(0.060 * L))
    d_cols = [np.ones(m, dtype=float), u_lin]
    if kd_max >= 1:
        ang_d = (2.0 * np.pi / L) * t[:, None] * np.arange(1, kd_max + 1, dtype=float)[None, :]
        d_cols.extend([np.cos(ang_d), np.sin(ang_d)])
    B_d = np.column_stack(d_cols)

    kf_min = max(kd_max + 1, int(np.ceil(0.065 * L)))
    kf_max = int(np.floor(0.82 * L))
    kf = np.arange(kf_min, kf_max + 1, dtype=float)
    ang_f = (2.0 * np.pi / L) * t[:, None] * kf[None, :]
    B_f = np.column_stack((np.cos(ang_f), np.sin(ang_f)))

    A = np.hstack((B_d, p4[:, None] * B_f))
    n_d = B_d.shape[1]
    n_f = B_f.shape[1]
    reg = np.empty(n_d + n_f, dtype=float)
    reg[:n_d] = 4e-4
    reg[n_d:] = 4e-3

    gram = A.T @ A
    gram.flat[:: n_d + n_f + 1] += reg
    c_fac = linalg.cho_factor(gram, overwrite_a=True, check_finite=False)
    theta = linalg.cho_solve(c_fac, A.T @ raw, check_finite=False)
    return B_f @ theta[n_d:]


def force(pad,witness,preload):
    x,p = unmix(pad.astype(float),witness.astype(float),preload)
    h = cardiac_wave(x)
    x,h = refine(x,h,p,witness)
    s = snoring(x-h,p)
    raw = signal.resample_poly((x-h)*p,1,125,padtype='line')
    flow_4 = separate_flow_drift(raw, np.clip(preload.astype(float), 0.5, 1.5))
    flow = np.clip(flow_4[::2], -5.0, 5.0)
    cardiac = np.clip(signal.resample_poly(h, 1, 10), -3.0, 3.0)
    snore = np.clip(s, -3.0, 3.0)
    return flow, cardiac, snore


def transfer(flow,cardiac):
    # Estimate J times at sub-frame resolution from a record-specific template.
    y = signal.resample_poly(cardiac.astype(float), 10, 1)
    pk,_ = signal.find_peaks(y,distance=205,height=.37*np.quantile(y,.987))
    pk = pk[(pk>96)&(pk<len(y)-136)]
    grid = np.arange(-95,135)
    tpl = np.median(y[pk[:,None]+grid],axis=0)
    m = signal.correlate(y,tpl,'valid', method='fft')
    candidates = pk[:,None]-95+np.arange(-9,10)
    candidates = np.clip(candidates,1,len(m)-2)
    k = candidates[np.arange(len(pk)),np.argmax(m[candidates],axis=1)]
    frac = .5*(m[k+1]-m[k-1])/np.maximum(1e-10,2*m[k]-m[k+1]-m[k-1])
    times = (k+95+np.clip(frac,-.5,.5))/500
    ibi = np.diff(times)
    med = ndimage.median_filter(ibi,7,mode='nearest')
    ok = (ibi>.73*med)&(ibi<1.32*med)
    hr = 60/np.interp(np.arange(2*len(flow))/4,times[1:][ok],ibi[ok])
    # Band-limited antiderivative, with even flux continuation.
    f = np.pad(flow.astype(float),120,mode='reflect')
    w = fft.rfftfreq(len(f),.5)
    window = np.interp(w,[0,.07,.107,.57,.81],[0,0,1,1,0])
    spec = fft.rfft(f)*window/(2j*np.pi*np.maximum(w,.001))
    v = fft.irfft(spec,n=2*len(f))[240:-240]*3
    core = v[20:-20]
    v = (v-core.mean())/max(core.std(),.01)
    return np.clip(hr,30,180),np.clip(v,-5,5)
