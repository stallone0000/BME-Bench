cat > phantom.py <<'PY'
"""Calibration and Gaussian component fitting for the projection phantom."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
from scipy.special import expit
from threadpoolctl import threadpool_limits

Y, X = np.mgrid[:64, :64].astype(float)
SMOOTH = 4.5


def unpack(reports):
    rows = reports.astype(float).copy()
    rows[..., 2:4] = np.log(np.maximum(rows[..., 2:4], 0.65))
    return rows


def gaussian(p, x=X, y=Y, blur=0., jac=False):
    cx, cy, log_s, log_t, angle, amp = p
    s2, t2 = np.exp(2 * np.array([log_s, log_t]))
    s, t = s2 + blur**2, t2 + blur**2
    ca, sa = np.cos(angle), np.sin(angle)
    dx, dy = x - cx, y - cy
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    us, vt = u / s, v / t
    base = np.sqrt(s2 * t2 / (s * t)) * np.exp(-0.5 * (u * us + v * vt))
    val = amp * base
    if not jac:
        return val
    return val, np.column_stack((
        val * (ca * us - sa * vt),
        val * (sa * us + ca * vt),
        val * (1 - s2 / s + s2 * us**2),
        val * (1 - t2 / t + t2 * vt**2),
        val * (vt * u - us * v),
        base,
    ))


def filtered(p, x=X, y=Y, blur=SMOOTH, jac=False):
    if not blur:
        return gaussian(p, x, y, jac=jac)
    if jac:
        val, grad = gaussian(p, x, y, jac=True)
        low, low_grad = gaussian(p, x, y, blur, jac=True)
        return val - low, grad - low_grad
    return gaussian(p, x, y) - gaussian(p, x, y, blur)


def region(p, radius):
    x, y = np.rint(p[:2]).astype(int)
    return (slice(max(0, y - radius), min(64, y + radius + 1)),
            slice(max(0, x - radius), min(64, x + radius + 1)))


def fit_one(target, initial, anchor, bounds, prior, blur, robust, radius,
            iterations):
    area = region(anchor, radius)
    x, y = X[area].ravel(), Y[area].ravel()
    obs = target[area].ravel()
    # Reflection changes a high-pass template near the edge. Downweight
    # pixels whose broad-scale baseline depends most on that extension.
    if blur:
        edge = np.minimum.reduce((x, y, 63 - x, 63 - y))
        weight = np.clip((edge + 1) / 7, 0.20, 1)
    else:
        weight = np.ones_like(x)
    prior_jac = np.diag(prior)

    def residual(p):
        return np.r_[weight * (filtered(p, x, y, blur) - obs),
                     prior * (p - anchor)]

    def derivative(p):
        _, grad = filtered(p, x, y, blur, jac=True)
        return np.vstack((weight[:, None] * grad, prior_jac))

    # Keep the Gaussian prior quadratic when using a robust pixel loss.
    def loss(z):
        r = np.sqrt(1 + z)
        result = np.stack((2 * (r - 1), 1 / r, -0.5 / r**3))
        result[:, -6:] = np.stack((z[-6:], np.ones(6), np.zeros(6)))
        return result

    lo, hi = bounds
    fit = least_squares(residual, np.clip(initial, lo + 1e-8, hi - 1e-8),
                        jac=derivative, bounds=bounds, x_scale='jac',
                        loss=loss if robust else 'linear', f_scale=robust or 1.,
                        max_nfev=iterations, ftol=.002)
    return fit.x


def limits(anchor, shift, shape, angle, low=.0, high=.24):
    span = np.array([shift, shift, shape, shape, angle, 0.])
    lo, hi = anchor - span, anchor + span
    lo[2:4] = np.maximum(lo[2:4], np.log(.62))
    hi[2:4] = np.maximum(lo[2:4] + .01, np.minimum(hi[2:4], np.log(9.)))
    lo[5], hi[5] = low, high
    return lo, hi


def matched_position(image, anchor, radius, blur, penalty):
    # Match the calibrated shape over a small translation grid. A positive
    # match must pay for displacement from the original sentence.
    r = 10
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    p = anchor.copy()
    p[:2], p[5] = 0., 1.
    kernel = filtered(p, xx, yy, blur)
    center = np.clip(anchor[:2].round().astype(int), 0, 63)
    cx, cy = center
    px = np.arange(cx - radius, cx + radius + 1)
    py = np.arange(cy - radius, cy + radius + 1)
    sub = image[np.clip(np.arange(py[0] - r, py[-1] + r + 1), 0, 63)[:, None],
                np.clip(np.arange(px[0] - r, px[-1] + r + 1), 0, 63)]
    windows = np.lib.stride_tricks.sliding_window_view(sub, kernel.shape)
    amps = np.einsum('ijkl,kl->ij', windows, kernel) / np.sum(kernel**2)
    distance = (px[None, :] - anchor[0])**2 + (py[:, None] - anchor[1])**2
    iy, ix = np.unravel_index(np.argmax(amps - penalty * distance), amps.shape)
    p = anchor.copy()
    p[:2] = px[ix], py[iy]
    p[5] = max(.001, amps[iy, ix])
    return p


def calibration_components(images, rows):
    result = np.empty_like(rows)
    for i, (image, anchors) in enumerate(zip(images, rows)):
        resid = image.astype(float).copy()
        pars = anchors.copy()
        maps = np.zeros((len(pars), 64, 64))
        order = np.argsort(-anchors[:, 5], kind='stable')
        for sweep in range(3):
            for j in order:
                a = anchors[j]
                resid += maps[j]
                init = pars[j] if sweep else matched_position(resid, a, 9, 0, .00045)
                pars[j] = fit_one(resid, init, a, limits(a, 13., 1., 1.65, .008, .33),
                                  np.array([.001, .001, .003, .003, .001, .01]),
                                  0., 0., 18, 15 if sweep == 0 else 9)
                maps[j] = gaussian(pars[j])
                resid -= maps[j]
        result[i] = pars
    return result


def design(rows):
    x = (rows[:, 0] - 31.5) / 17.
    y = (rows[:, 1] - 31.5) / 16.
    side = np.where(x < 0, -1., 1.)
    local = x - .85 * side
    c, s = np.cos(2 * rows[:, 4]), np.sin(2 * rows[:, 4])
    features = np.column_stack((np.ones(len(x)), x, y, side, local, side*y,
                                x*y, y*y, x*x, local*y*y, y**3, local**2*y,
                                side*y*y, side*local**2, local**3))
    descriptors = np.column_stack((rows[:, 2] - 1.15, rows[:, 3] - .65,
                                   c, s, (rows[:, 5] - .09) / .03))
    return features, descriptors


def adjustments(rows, fitted):
    change = fitted - rows
    # Resolve the equivalent descriptions obtained by swapping ellipse axes.
    alt = fitted.copy()
    alt[:, 2:4] = fitted[:, [3, 2]]
    alt[:, 4] += np.pi / 2
    other = alt - rows
    for d in (change, other):
        d[:, 4] = (d[:, 4] + np.pi / 2) % np.pi - np.pi / 2
    swap = np.sum(other[:, 2:4]**2, axis=1) + .5 * other[:, 4]**2 < (
        np.sum(change[:, 2:4]**2, axis=1) + .5 * change[:, 4]**2)
    change[swap] = other[swap]
    change[:, 5] = np.log(np.maximum(fitted[:, 5], .001) / np.maximum(rows[:, 5], .001))
    return change


def transfer(rows, change, test):
    spatial, shape = design(rows)
    ts, td = design(test)
    result = np.empty((len(test), 6))
    errors = np.empty_like(change)
    for j in range(6):
        if j < 2:
            a, b = spatial, ts
            penalty = np.array([.001, .2, .2, .2, .2, .4, .6, .8, .8, 2., 1.5, 2.,
                                1.5, 2., 3.])
        else:
            a, b = np.column_stack((spatial, shape)), np.column_stack((ts, td))
            penalty = np.r_[.001, np.full(5, .7), np.full(9, 2.5), np.full(5, 3.)]
        y = change[:, j]
        w = np.ones(len(y))
        for _ in range(4):
            at = a.T * w
            c = np.linalg.solve(at @ a + np.diag(penalty), at @ y)
            e = y - a @ c
            scale = max(.015, np.median(np.abs(e)) * 1.4826)
            w = np.minimum(1., 2.6 * scale / np.maximum(np.abs(e), 1e-8))
        errors[:, j] = e
        result[:, j] = b @ c
    return result, errors


def calibrate(cal_images, cal_reports, reports):
    rows = unpack(cal_reports)
    fits = calibration_components(cal_images, rows)
    flat = rows.reshape(-1, 6)
    test = unpack(reports)
    delta, errors = transfer(flat, adjustments(flat, fits.reshape(-1, 6)),
                             test.reshape(-1, 6))
    delta = delta.reshape(test.shape)
    test[..., :5] += delta[..., :5]
    test[..., 2:4] = np.clip(test[..., 2:4], np.log(.65), np.log(8.5))
    test[..., 5] *= np.exp(np.clip(delta[..., 5], -.85, .85))
    return test, errors


def proxy(cal_images, cal_reports, reports):
    with threadpool_limits(limits=1, user_api='blas'):
        anchors, errors = calibrate(cal_images, cal_reports, reports)
        # Integrate modest positional scatter without erasing the patchwise
        # variance of an individual component.
        position = np.minimum(.85, 1.4826 * np.median(np.abs(errors[:, :2]), axis=0))
        blur = .65 * np.sqrt(np.mean(position**2))
        return np.asarray([sum(gaussian(p, blur=blur) for p in study)
                           for study in anchors], dtype=np.float32).clip(0, .8)
PY
cat >> phantom.py <<'PY'


def background_removed(image):
    return image - gaussian_filter(image, SMOOTH, mode='reflect')


def nuisance_components(resid, anchors, pars, noise):
    """Find coherent positive residuals whose centres are outside fitted peaks."""
    response = gaussian_filter(resid, 1.15) - .7 * gaussian_filter(resid, 4.)
    response[:4] = response[-4:] = -1
    response[:, :4] = response[:, -4:] = -1
    local = maximum_filter(response, size=7)
    yy, xx = np.where((local == response) & (response > max(.013, 1.65 * noise)))
    order = np.argsort(-response[yy, xx], kind='stable')
    models = []
    for index in order[:12]:
        x, y = xx[index], yy[index]
        distance = np.sum((pars[:, :2] - (x, y))**2, axis=1)
        nominal = np.sum((anchors[:, :2] - (x, y))**2, axis=1)
        if np.any((distance < 3.1**2) & (pars[:, 5] > .025)) or nominal.min() < 2.8**2:
            continue
        if any(np.sum((p[:2] - (x, y))**2) < 5.5**2 for p, _ in models):
            continue
        if gaussian_filter is None:
            break
        if resid[y, x] < .011:
            continue
        a = np.array([x, y, np.log(2.8), np.log(1.8), 0., .06])
        a[5] = max(.025, resid[y, x] * 1.25)
        p = fit_one(resid, a, a, limits(a, 3.2, 1.35, 2.6, .0, .34),
                    np.array([.005, .005, .012, .012, .0002, .06]),
                    SMOOTH, max(.012, 2.4 * noise), 13, 14)
        added = filtered(p)
        if p[5] < .035 or np.linalg.norm(added) < max(.062, 8 * noise):
            continue
        resid -= added
        models.append((p, added))
        if len(models) == 4:
            break
    return models


def evidence(pars, anchors, noise):
    offset = pars - anchors
    # At low eccentricity the angle is poorly identified and matters less.
    elongation = np.minimum(1., np.abs(anchors[:, 2] - anchors[:, 3]) * 2.)
    odd = (np.sum(offset[:, :2]**2, axis=1) / 2.3**2
           + np.sum(offset[:, 2:4]**2, axis=1) / .34**2
           + (offset[:, 4] * elongation / .46)**2)
    peak = pars[:, 5]
    ratio = peak / np.maximum(.035, anchors[:, 5])
    size = np.exp(np.mean(pars[:, 2:4], axis=1))
    threshold = np.maximum(.46, (0.019 + noise * (1.1 + .5 / size))
                           / np.maximum(.035, anchors[:, 5]))
    threshold += .038 * np.maximum(odd - 2., 0.)
    return expit((ratio - threshold) / .115)


def ground(image, anchors):
    data = background_removed(image.astype(float))
    # The median absolute fine-scale residual measures pixel noise without
    # treating slow subtraction bias as independent pixel errors.
    fine = data - gaussian_filter(data, .95)
    noise = np.clip(1.4826 * np.median(np.abs(fine - np.median(fine))), .0025, .023)
    resid = data.copy()
    pars = np.array([matched_position(data, a, 5, SMOOTH, .0017) for a in anchors])
    order = np.argsort(-pars[:, 5] / np.maximum(.04, anchors[:, 5]), kind='stable')
    maps = np.zeros((len(pars), 64, 64))
    pri = np.array([.006, .006, .033, .033, .015, .17])
    bounds = [limits(a, 6.1, .74, 1.05, .0, .27) for a in anchors]
    scale = max(.012, 2.5 * noise)
    for sweep in range(3):
        if sweep == 1:
            nuisance = nuisance_components(resid, anchors, pars, noise)
        for j in order:
            a = anchors[j].copy()
            resid += maps[j]
            a[5] = 0.
            if sweep and pars[j, 5] < .018:
                pars[j] = matched_position(resid, anchors[j], 4, SMOOTH, .0022)
            pars[j] = fit_one(resid, pars[j], a, bounds[j], pri, SMOOTH, scale,
                              16, 14 if sweep == 0 else 9)
            maps[j] = filtered(pars[j])
            resid -= maps[j]
        if sweep == 1:
            for p, old in nuisance:
                resid += old
                q = fit_one(resid, p, p, limits(p, 1.4, .42, .55, .0, .34),
                            np.array([.011, .011, .026, .026, .006, .04]),
                            SMOOTH, scale, 15, 8)
                resid -= filtered(q)

    support = evidence(pars, anchors, noise)
    # Refit with a weak peak prior conditional on the row having support.
    # Faint background fits should not draw attenuation away from an
    # adjacent, strongly supported sentence.
    strength = np.clip((support - .18) / .55, 0., 1.)
    resid += np.sum(maps * (1. - strength[:, None, None]), axis=0)
    for j in order:
        if support[j] < .14:
            pars[j] = anchors[j]
            continue
        resid += maps[j] * strength[j]
        pars[j] = fit_one(resid, pars[j], anchors[j], bounds[j],
                          np.array([.006, .006, .032, .032, .015, .36]),
                          SMOOTH, scale, 16, 10)
        resid -= strength[j] * filtered(pars[j])
    return pars, support


def encode(cal_images, cal_reports, images, reports):
    with threadpool_limits(limits=1, user_api='blas'):
        anchors, _ = calibrate(cal_images, cal_reports, reports)
        n = len(images)
        keys = np.zeros((n, 4096, 8), dtype=np.float32)
        queries = np.zeros((n, 4, 8), dtype=np.float32)
        words = np.zeros_like(queries)
        visual = np.zeros((n, 5, 8), dtype=np.float32)
        mass = np.zeros((n, 4), dtype=np.float32)
        for j in range(4):
            queries[:, j, j] = np.sqrt(8.)
            words[:, j, j] = 1.
        for i, (image, a) in enumerate(zip(images, anchors)):
            rows, support = ground(image, a)
            for j, (p, prob) in enumerate(zip(rows, support)):
                shape = gaussian(np.r_[p[:5], 1.]).ravel()
                mass[i, j] = min(30., min(p[5], .34) * shape.sum())
                keys[i, :, j] = np.log(np.maximum(shape, 1e-30))
                # The fifth visual token competes independently with each
                # sentence's own visual slot. Off-diagonal slots contribute
                # negligible association weight.
                prob = np.clip(prob, 1e-5, 1 - 1e-5)
                visual[i, :4, j] = -4.
                visual[i, j, j] = 1.
                visual[i, 4, j] = 1. - .1 * np.log(prob / (1. - prob))
        return queries, keys, mass, words, visual
PY
sed -i '/        if gaussian_filter is None:/,+1d' phantom.py
sed -i '/    raise NotImplementedError/ c\    from phantom import encode\n\n    return encode(cal_images, cal_reports, images, reports)' encoder.py
sed -i '/    raise NotImplementedError/ c\    from phantom import proxy\n\n    return proxy(cal_images, cal_reports, reports)' alignment.py
cp phantom.py /tmp/phantom_baseline.py
python3 - <<'PY'
p='phantom.py'
s=open(p).read().replace('from scipy.ndimage', 'from scipy.linalg import helmert\nfrom scipy.ndimage',1)
a=s.index('def proxy(')
b=s.index('def background_removed',a)
s=s[:a]+'''def patch_rows(image):
    return image.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)


def forecast_image(anchors, offsets, contrast_basis):
    # Independent component errors contribute a within-component covariance
    # term in addition to the Gram matrix of the expected patch profiles.
    mean = np.zeros((64, 64))
    scatter = np.zeros((64, 64))
    for anchor in anchors:
        draws = anchor + offsets
        draws[:, 5] = anchor[5] * np.exp(offsets[:, 5])
        patches = np.stack([patch_rows(gaussian(p)) for p in draws])
        center = patches.mean(axis=0)
        mean += center
        projected = (patches - center) @ contrast_basis.T
        deviations = projected.transpose(1, 0, 2).reshape(64, -1)
        scatter += deviations @ deviations.T / len(draws)

    projected_mean = mean @ contrast_basis.T
    gram = projected_mean @ projected_mean.T + scatter
    eigenvalues, vectors = np.linalg.eigh(gram)
    factor = vectors[:, 1:] * np.sqrt(eigenvalues[1:].clip(0))
    # Orient the covariance factor by proximity to the expected detector
    # samples. Patch offsets restore nonnegativity without changing covariance.
    left, _, right = np.linalg.svd(factor.T @ projected_mean, full_matrices=False)
    patches = (factor @ left @ right) @ contrast_basis
    baseline = np.maximum(mean.mean(axis=1), -patches.min(axis=1))
    patches += baseline[:, None]
    return patches.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)


def proxy(cal_images, cal_reports, reports):
    with threadpool_limits(limits=1, user_api='blas'):
        anchors, errors = calibrate(cal_images, cal_reports, reports)
        scale = 1.4826 * np.median(np.abs(errors), axis=0)
        scale = np.clip(scale, .0001, [.95, .95, .21, .21, .24, .23])
        # The symmetric points reproduce the residuals' first two moments
        # without making the forecast depend on random draws at inference.
        step = np.diag(np.sqrt(6.) * scale)
        offsets = np.concatenate((step, -step))
        basis = helmert(64)
        return np.asarray([forecast_image(a, offsets, basis) for a in anchors],
                          dtype=np.float32).clip(0, .8)


'''+s[b:]
open(p,'w').write(s)
PY
cp phantom.py /tmp/phantom_ensemble.py
python3 - <<'PY'
p='phantom.py'
s=open(p).read()
s=s.replace('threshold += .038 * np.maximum(odd - 2., 0.)','threshold += .062 * np.maximum(odd - 2., 0.)')
s=s.replace('pri = np.array([.006, .006, .033, .033, .015, .17])','pri = np.array([.012, .012, .065, .065, .031, .21])')
s=s.replace('np.array([.006, .006, .032, .032, .015, .36])','np.array([.012, .012, .065, .065, .031, .72])')
open(p,'w').write(s)
PY
cp phantom.py /tmp/phantom_strong.py
python3 - <<'PY'
p='phantom.py'
s=open(p).read().replace('gaussian_filter, maximum_filter','gaussian_filter, gaussian_filter1d, maximum_filter')
a=s.index('def evidence')
s=s[:a]+'''def line_geometry():
    angles = np.arange(48) * np.pi / 48
    normal = (np.cos(angles)[:, None] * (X.ravel() - 31.5)
              + np.sin(angles)[:, None] * (Y.ravel() - 31.5))
    bins = np.rint(normal + 46).astype(np.intp)
    counts = np.stack([np.bincount(row, minlength=93) for row in bins])
    return bins, counts


LINE_BINS, LINE_COUNTS = line_geometry()


def remove_lines(resid, noise):
    """Subtract narrow signed profiles that persist along a long detector chord."""
    flat = resid.ravel()
    for _ in range(2):
        profiles = np.stack([np.bincount(row, flat, minlength=93) for row in LINE_BINS])
        profiles = gaussian_filter1d(profiles, .8, axis=1) / np.maximum(
            gaussian_filter1d(LINE_COUNTS.astype(float), .8, axis=1), 1.)
        profiles -= gaussian_filter1d(profiles, 4., axis=1)
        confidence = np.clip((LINE_COUNTS - 31.) / 21., 0., 1.)
        score = np.abs(profiles) * confidence
        angle, center = np.unravel_index(np.argmax(score), score.shape)
        if score[angle, center] < max(.009, 1.1 * noise):
            break
        distance = np.arange(93) - center
        profile = .95 * profiles[angle] * np.exp(-.5 * (distance / 5.5)**2)
        flat -= profile[LINE_BINS[angle]]


'''+s[a:]
s=s.replace('if sweep == 1:\n            nuisance = nuisance_components(resid, anchors, pars, noise)','if sweep == 1:\n            remove_lines(resid, noise)\n            nuisance = nuisance_components(resid, anchors, pars, noise)')
open(p,'w').write(s)
PY
cp phantom.py /tmp/phantom_lines.py
python3 - <<'PY'
p='phantom.py'
s=open(p).read()
a=s.index('def transfer('); b=s.index('def calibrate(',a)
s=s[:a]+'''def local_basis(rows):
    gx, gy = np.meshgrid([13., 24., 40., 51.], [9., 21., 33., 45., 56.])
    dx = rows[:, 0, None] - gx.ravel()
    dy = rows[:, 1, None] - gy.ravel()
    return np.exp(-.5 * ((dx / 8.)**2 + (dy / 9.)**2))


def transfer(rows, change, test):
    spatial, shape = design(rows)
    ts, td = design(test)
    location, tl = local_basis(rows), local_basis(test)
    result = np.empty((len(test), 6))
    errors = np.empty_like(change)
    for j in range(6):
        if j < 2:
            a, b = np.column_stack((spatial, location)), np.column_stack((ts, tl))
            penalty = np.r_[.001, .2, .2, .2, .2, .4, .6, .8, .8, 2., 1.5, 2.,
                            1.5, 2., 3., np.full(location.shape[1], 3.)]
        else:
            interactions = (spatial[:, 1:3, None] * shape[:, None, :]).reshape(len(rows), 10)
            ti = (ts[:, 1:3, None] * td[:, None, :]).reshape(len(test), 10)
            a = np.column_stack((spatial, shape, interactions, location))
            b = np.column_stack((ts, td, ti, tl))
            penalty = np.r_[.001, np.full(5, .7), np.full(9, 2.5), np.full(5, 3.),
                            np.full(10, 12.), np.full(location.shape[1], 6.)]
        y = change[:, j]
        w = np.ones(len(y))
        for _ in range(3):
            at = a.T * w
            c = np.linalg.solve(at @ a + np.diag(penalty), at @ y)
            e = y - a @ c
            scale = max(.015, np.median(np.abs(e)) * 1.4826)
            w = np.minimum(1., 2.6 * scale / np.maximum(np.abs(e), 1e-8))
        at = a.T * w
        normal, rhs = at @ a, at @ y
        best = np.inf
        for shrinkage in (8., 2., .5, .125):
            system = normal + np.diag(shrinkage * penalty)
            leverage = np.sum(a.T * np.linalg.solve(system, at), axis=0)
            c = np.linalg.solve(system, rhs)
            e = y - a @ c
            score = np.mean(w * (e / np.maximum(1. - leverage, .1))**2)
            if score < best:
                best = score
                errors[:, j] = e
                result[:, j] = b @ c
    return result, errors


'''+s[b:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='phantom.py'
s=open(p).read()
s=s.replace('LINE_BINS, LINE_COUNTS = line_geometry()', '''LINE_BINS, LINE_COUNTS = line_geometry()
LINE_NORM = np.maximum(gaussian_filter1d(LINE_COUNTS.astype(float), .8, axis=1), 1.)
LINE_CONFIDENCE = np.clip((LINE_COUNTS - 31.) / 21., 0., 1.)''')
s=s.replace('profiles = gaussian_filter1d(profiles, .8, axis=1) / np.maximum(\n            gaussian_filter1d(LINE_COUNTS.astype(float), .8, axis=1), 1.)','profiles = gaussian_filter1d(profiles, .8, axis=1) / LINE_NORM')
s=s.replace('        confidence = np.clip((LINE_COUNTS - 31.) / 21., 0., 1.)\n        score = np.abs(profiles) * confidence','        score = np.abs(profiles) * LINE_CONFIDENCE')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='phantom.py'
s=open(p).read()
s=s.replace('        scale = 1.4826 * np.median(np.abs(errors), axis=0)\n        scale = np.clip(scale, .0001, [.95, .95, .21, .21, .24, .23])','''        centered = errors - np.median(errors, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(centered), axis=0), .0001)
        standardized = np.clip(centered / scale, -2.7, 2.7)
        standardized -= standardized.mean(axis=0)
        standardized /= np.maximum(np.linalg.norm(standardized, axis=0), .001)
        correlation = .65 * np.eye(6) + .35 * standardized.T @ standardized
        scale = np.minimum(scale, [.95, .95, .21, .21, .24, .23])''')
s=s.replace('        step = np.diag(np.sqrt(6.) * scale)','        step = np.sqrt(6.) * np.linalg.cholesky(correlation).T * scale')
open(p,'w').write(s)
PY
cp phantom.py /tmp/phantom_full.py
python3 - <<'PY'
p='phantom.py'
s=open(p).read()
s=s.replace('        for sweep in range(3):\n            for j in order:', '''        for sweep in range(3):
            for j in order:
                if sweep == 2:
                    distance = np.linalg.norm(pars[:, :2] - pars[j, :2], axis=1)
                    if not np.any((distance > 0) & (distance < 13.)):
                        continue''',1)
s=s.replace('                                  0., 0., 18, 15 if sweep == 0 else 9)','                                  0., 0., 15, 13 if sweep == 0 else 8)')
s=s.replace('    for sweep in range(3):\n        if sweep == 1:', '    for sweep in range(2):\n        if sweep == 1:')
s=s.replace('                              16, 14 if sweep == 0 else 9)','                              15, 13 if sweep == 0 else 10)')
s=s.replace('                          SMOOTH, scale, 16, 10)','                          SMOOTH, scale, 15, 9)')
open(p,'w').write(s)
PY
