import numpy as np


### smooth a 1D curve with a Gaussian filter and baseline removal
def smooth_curve_gaussian(y, sigma_frames, baseline_frames, clip_nonneg):
    y = np.asarray(y, dtype=np.float64)
    if int(y.size) < 5:
        return y.copy()

    bf = int(baseline_frames)
    if bf < 1:
        base = 0.0
    else:
        bf = int(min(bf, int(y.size)))
        base = float(np.mean(y[:bf]))

    # remove baseline so smoothing mainly acts on the bolus shaped residual
    y0 = np.subtract(y, base)

    # read sigma and fallback sigma to avoid invalid smoothing configuration
    sig = float(sigma_frames)
    if (not np.isfinite(sig)) or sig <= 0.0:
        sig = 1.5

     # apply Gaussian smoothing ("nearest" used to avoid edge artifacts)
    from scipy.ndimage import gaussian_filter1d
    ys = gaussian_filter1d(y0, sigma=sig, mode="nearest")

    # add baseline back
    ys = ys + base

    # (concentration should not be negative)
    if bool(clip_nonneg):
        ys = np.maximum(ys, 0.0)

    return ys.astype(np.float64)


### robust median of positive finite values (for constructing priors for inflow and volume)
def robust_median_positive(a, eps):
    a = a[np.isfinite(a) & (a > 0.0)]

    # remove ROI with samples less than 20 for robustness
    if int(a.size) < 20:
        return float(eps)

    v = float(np.median(a))
    if v <= 0.0:
        return float(eps)
    return v


### build weights from a normalized AIF like curve
def weight_from_aif(a):
    w = a.astype(np.float64).copy()
    w = np.subtract(w, float(np.min(w)))
    mx = float(np.max(w))
    if mx > 0.0:
        w = w / mx
    w = np.clip(w, 0.0, 1.0)
    return 0.2 + 0.8 * w


### Peak map from tracer concentration after baseline subtraction
def compute_peak_map(ctc, baseline_frames):
    # temporal dimension (the 4-th) from ctc curve (tracer concentration)
    t_len = int(ctc.shape[3])
    bf = int(min(int(baseline_frames), t_len))
    if bf < 1:
        base = np.zeros(ctc.shape[:3], dtype=np.float64)
    else:
        base = np.mean(ctc[..., :bf].astype(np.float64), axis=3)

    d = np.subtract(ctc.astype(np.float64), base[..., None])
    d = np.maximum(d, 0.0)
    peak = np.max(d, axis=3)
    return peak.astype(np.float64)


### Choose a threshold on the peak map using percentiles inside a mask
def choose_peak_threshold(peak, mask):
    v = peak[mask]
    v = v[np.isfinite(v)]
    if int(v.size) < 100:
        return 0.0

    p20 = float(np.percentile(v, 20.0))
    p80 = float(np.percentile(v, 80.0))
    span = float(max(float(np.subtract(p80, p20)), 1.0 / 1e12))
    thr = float(max(p20 + 0.02 * span, 0.0))
    return thr




def recover_input(data):
    panel = data["panel"]
    # Pilot curve, then reject displaced vessels as whole curves.
    time = np.arange(panel.shape[2])*float(data['dt'])
    early = np.clip(panel[..., time <= 10.8],0,1).sum(-1)
    idx = np.argsort(-early,axis=1)[:,:12]
    center = np.median(np.take_along_axis(panel,idx[:,:,None],axis=1), axis=1)
    distance = np.minimum((panel-center[:,None])**2, .006).mean(-1)
    keep = distance <= 2.3*np.quantile(distance, .22, axis=1, keepdims=True)
    a = np.median(np.where(keep[...,None], panel, center[:,None]), axis=1)
    for _ in range(3):
        w = keep[...,None]/(1+((panel-a[:,None])/.044)**4)
        a = (w*panel).sum(1)/w.sum(1)
    # Smooth within the two-pulse acquisition family.
    # Fit all strips together. Include the sampled peak in the derivative
    # since it changes with both onset and width.
    def pulse(u):
        u = np.maximum(u, 0.)
        base = u*u*np.exp(-u)
        return base*u, base*(3-u)

    def evaluate(x):
        start, width, gap, ratio = x.T[...,None]
        u = (time-start)/width
        v = (time-start-gap)/(1.62*width)
        first, du = pulse(u)
        second, dv = pulse(v)
        late = ratio*dv/1.62
        y = first+ratio*second
        jac = np.stack([-(du+late)/width, -(du*u+ratio*dv*v)/width,
                        -late/width, second], axis=1)
        peak = y.argmax(1)
        scale = y.max(1, keepdims=True)
        y /= scale
        slope = jac[np.arange(len(x)),:,peak]
        return y, (jac-slope[:,:,None]*y[:,None])/scale[:,None]

    x = np.tile([4.,1.3,10.,.2], (len(a),1))
    for scale in [.2,.1,.05,.025,.012,.006]+[.005]*8:
        y,J = evaluate(x)
        r = a-y
        weighted = J/np.hypot(1.,r[:,None]/scale)
        normal = weighted @ J.swapaxes(1,2) + 1e-6*np.eye(4)
        step = np.linalg.solve(normal, weighted @ r[...,None])[...,0]
        x = np.clip(x+step, [3.,.8,7.,.05], [5.,2.2,13.,.4])
    return evaluate(x)[0]
