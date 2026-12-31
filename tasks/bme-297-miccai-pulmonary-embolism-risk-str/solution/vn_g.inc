from scipy.ndimage import gaussian_filter1d

# Inverse covariance of correlated boundary errors with an unknown radius scale.
_ix = np.arange(32)
_K = gaussian_filter1d(np.eye(32), 1, axis=0)
_W = np.linalg.inv(.45*np.eye(32) + 1.35*_K@_K.T + .38)


def register(case):
    level = case["level"]
    group = np.where(level <= 2, -1, np.where(level == 3, np.arange(len(level)), case["parent"]))
    groups, inv = np.unique(group, return_inverse=True)
    radius = case["radius"]
    units = radius[:, 0].mean(axis=-1)
    y = (case["hu"]-45) / case["blood"][:, :, None]
    h = np.clip(1-y, -.1, 1)
    vals = np.arange(-3, 4)
    js = _ix + 4 + vals[:, None]
    # Compare wall geometry and robust agreement of contrast deficits.
    dr = (radius[:, 0, None, 4:36] - radius[:, 1, js]) / units[:, None, None]
    energy = ((dr @ _W)*dr).sum(2)
    scale = np.maximum(.002, energy.min(1)/32)
    wall = -.5*energy/scale[:, None]
    a = h[:, 0, None, 4:36]
    b = h[:, 1, js]
    sigma = np.linalg.norm(case["noise"]/case["blood"], axis=1)
    err = (a-b)/sigma[:, None, None]
    concordance = np.nansum(1.4/(1 + .33*err**2)-.8, axis=2)
    ll = wall + 1.35*concordance
    joint = np.stack([ll[group == k].sum(0) for k in groups])
    joint[:, 3] += 1.25
    # Absolute error minimizes at the marginal median.
    pdf = np.exp(joint-joint.max(1, keepdims=True))
    cdf = np.cumsum(pdf, axis=1)
    return vals[(cdf < .5*cdf[:, -1:]).sum(1)][inv]
