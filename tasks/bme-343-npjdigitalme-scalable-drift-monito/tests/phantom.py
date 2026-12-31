"""Independent virtual radiology networks. No patient data."""
import numpy as np
from scipy.special import expit

# Dominant challenge pair, throughput, ramp propensity, gap risk, noise, coupling
SITES = [
    (1, 2, 24, .25, .01, 1., .35),    # portable overload
    (2, 3, 19, .80, .02, 1., .68),    # mixed alveolar/interstitial surge
    (3, 1, 32, .45, .00, 1.25, .48),  # emergency intake
    (4, 1, 21, .20, .04, 1., .60),    # mobile low exposure
    (5, 3, 26, .25, .02, 1.1, .52),   # queue mismatch in a surge
    (6, 2, 20, .65, .02, .9, .61),    # score version rollout
    (1, 6, 13, .55, .06, .9, .33),    # intermittent remote feed
    (4, 5, 25, .30, .02, 1.2, .70),   # detector replacement and linkage
    (3, 6, 22, .80, .03, 1.1, .68),   # opacity and recalibration
    (2, 5, 16, .35, .05, 1., .45),    # ward congestion
    (6, 5, 29, .15, .01, 1., .64),    # output-only failures
    (4, 2, 18, .65, .04, 1.15, .60),  # exposure and fluid burden
]


def radiographs(rng, mode, site):
    _, _, _, _, _, noise, _ = SITES[site]
    n = len(mode)
    z = rng.standard_normal((18, n))
    # Continuous anatomical liability and acquisition parameters.
    age = np.clip(59 + 16*z[0] + 6*(mode == 2), 18, 96)
    ap = rng.random(n) < np.choose(mode, [.23, .91, .46, .34, .49, .23, .23])
    unit = (rng.random(n) < .18 + .42*ap).astype(float)
    unit[(mode == 4) & (rng.random(n) < .34)] = 2
    mas = 2.9 + .24*z[1] - .38*ap - .53*(mode == 4) + .06*(site % 4)
    heart = .26*z[0] + z[2] + .5*(mode == 2) + .17*ap
    fluid = .39*heart + .91*z[3] + 1.36*(mode == 2) + .18*ap
    focal = .24*fluid + z[4] + 1.49*(mode == 3)
    labels = np.column_stack((heart > .92, fluid > 1.12, focal > .98)).astype(float)
    # Frontal projection. Source to detector distance and object depth in cm.
    sid = np.where(ap, 105., 180.) + 3*z[5]
    mag = sid / (sid - np.where(ap, 19., 7.))
    width = 14. + 1.48*heart + .55*z[6]
    span = width * mag
    sigma = noise * np.exp(.5*(3.-mas))
    # Integrate transmitted intensity at bilateral lung ROI ray bundles.
    # Ellipsoid chord lengths; fluid is diffuse, focal attenuation asymmetric.
    left = right = 0.
    for u, v in ((-2., -3.), (1., -2.), (0., 3.), (2., 1.)):
        chord = 15*np.sqrt(np.maximum(0., 1-(u/5)**2-(v/10)**2))
        thickness = chord * (.064 + .009*fluid) + .05*z[7]
        left += np.exp(-thickness - .22*np.maximum(.0, focal+.5) *
                       np.maximum(0., 1.-((u-1)**2+(v+1)**2)/23))
        right += np.exp(-thickness)
    # Fixed appearance descriptor and fixed finding heads.
    a = (span-15.5)/1.9 + .21*sigma*z[8]
    b = (-np.log(right/4)-.86)*7.5 + .23*sigma*z[9]
    c = np.log(right/left)*9 + .26*sigma*z[10]
    texture = .64*z[11] + .46*ap + .32*unit + 1.25*(mode == 4)
    pose = .92*z[12] + .78*ap - .25*b
    blur = (mode == 4)
    logits = np.column_stack((
        1.36*a - .68*ap + .17*pose - 1.65,
        1.53*b + .23*a - .12*texture - 1.72,
        1.52*c + .31*b - 2.03))
    logits += (.60*noise + 1.1*blur)[:, None]*z[13:16].T
    upgrade = mode == 6
    logits[upgrade] = logits[upgrade]*[.62, 1.16, .71] + [.43, .96, -.92]
    # Broken study-to-result association, preserving the entire score marginal.
    broken = np.flatnonzero(mode == 5)
    if len(broken) > 1:
        idx = rng.permutation(broken)
        logits[idx] = logits[np.roll(idx, 1)]
    x = np.column_stack((ap, unit, age, mas, a, b, c, texture, pose, expit(logits)))
    return x, labels


def trajectory(rng, site, days, calendar):
    one, two, _, smooth, _, _, paired = SITES[site]
    current = np.eye(7)[0]
    path = []
    for length, ramp in calendar:
        target = np.zeros(7)
        if rng.random() > .19:
            i = rng.choice([one, two]) if rng.random() < .66 else rng.integers(1, 7)
            j = (two if i == one else one) if rng.random() < .63 else rng.integers(1, 7)
            total = rng.uniform(.22, .88)
            fraction = rng.uniform(.21, .62) if rng.random() < paired else 0.
            target[i] = total*(1-fraction)
            target[j] += total*fraction
        target[0] = 1-target.sum()
        if rng.random() < .17:
            ramp = rng.integers(1, 6)
        if rng.random() < .13:
            target = current
        for j in range(length):
            p = current + min(1., (j+1)/ramp)*(target-current)
            # minor fluctuations of referral mix
            q = p[1:] * rng.uniform(.95, 1.05, 6)
            path.append(np.r_[1-q.sum(), q])
        current = target
    return path[:days]


def network(seed, site, wards=72, days=96):
    rng = np.random.default_rng(np.random.SeedSequence([seed, site]))
    m = 2304
    x, y = radiographs(rng, np.repeat(np.arange(7), m), site)
    # Hospital-wide schedule changes overlap with unit-specific deployments.
    def calendar():
        return [(rng.integers(6, 18), rng.integers(3, 8) if rng.random() < SITES[site][3] else 1)
                for _ in range(days//6+1)]
    streams = []
    for _ in range(wards//6):
        schedule = calendar()
        routes = [trajectory(rng, site, days, schedule),
                  trajectory(rng, site, days, schedule if rng.random() < .55 else calendar())]
        membership = rng.permutation([0,0,0,1,1,1])
        for i in membership:
            # A small independent local intake overlays the central worklist.
            local = np.array(trajectory(rng, site, days, calendar()))
            f = rng.uniform(.0,.09)
            streams.append((1-f)*np.array(routes[i]) + f*local)
    p = np.array(streams).transpose(1, 0, 2)
    volume, gap = SITES[site][2:5:2]
    counts = rng.poisson(volume*np.where(np.arange(days)%7 >= 5, .56, 1.))
    counts[rng.random(days)<gap] = 0
    counts = np.clip(counts, 0, 48)
    w = np.repeat(p, counts, axis=0)
    modes = (rng.random(w.shape[:2])[..., None] > w.cumsum(2)).sum(2)
    scans, _ = radiographs(rng, modes.ravel(), site)
    batch = np.split(scans.reshape(-1, wards, 12), counts.cumsum()[:-1])
    return x.reshape(7,m,12), y.reshape(7,m,3), p, [z.transpose(1,0,2) for z in batch]
