
from tracking import sample, project, blur, basis, RANGE_MM


def consensus(a, weights, tau):
    center = np.median(a, axis=0)
    for _ in range(3):
        wt = weights/(1+((a-center)/tau)**2)
        center = (a*wt).sum(0)/np.maximum(wt.sum(0), 1e-12)
    return center


def refine_exposure(colors, weights, frames):
    """Estimate affine corrections from corresponding unsaturated RGB samples.

    Both images are noisy. Use the ratio of centered RMS contrasts for
    the slope, with joint residual weights for the two centered moments.
    """
    anchor = colors[0]
    for rgb, w, f in zip(colors[1:], weights[1:], frames[1:]):
        support = (weights[0] * w)[:, None]
        slope, bias = 1., 0.
        for _ in range(3):
            residual = rgb - (slope * anchor + bias)
            wt = support / (1 + (residual / .025)**2)
            total = wt.sum()
            if total < 1:
                break
            x = (wt * anchor).sum() / total
            y = (wt * rgb).sum() / total
            vx = (wt * (anchor-x)**2).sum() / total
            vy = (wt * (rgb-y)**2).sum() / total
            # Shrink the ratio toward unity if contrast is near the noise floor.
            slope = np.sqrt((vy + .01**2) / (vx + .01**2))
            bias = y - slope*x
        rgb -= bias
        rgb /= slope
        f['offset'] += f['gain'] * bias
        f['gain'] *= slope
        f['image'][..., 1] = (f['rgb'].mean(2)-f['offset']) / f['gain']


def combine(frames, poses, uv, K, dep):
    h, w = dep.shape
    rays = np.column_stack([uv.reshape(-1, 2), np.ones(h*w)])
    points = rays*dep.reshape(-1, 1)
    depths, colors, dw, cw = [], [], [], []
    for index, (f, pose) in enumerate(zip(frames, poses)):
        p, xy = project(points, pose, K)
        # The identity projection is exact, even at border pixel centers.
        if index == 0:
            xy[:] = np.indices((h, w))[::-1].reshape(2, -1).T
        data = np.dstack([f['image'][..., 0], f['rgb'], f['valid'], f['clean']]).astype('f')
        d, r, g, b, valid, clean = sample(data, xy).T
        drift = f['drift']
        d = d/(1+d*(basis(*(p[:, :2]/p[:, 2:]).T)@drift)/RANGE_MM**2)
        rgb = (np.stack([r, g, b], 1)-f['offset'])/f['gain']
        vis = (xy[:, 0]>=0)&(xy[:, 0]<=w-1)&(xy[:, 1]>=0)&(xy[:, 1]<=h-1)
        depths.append(dep.ravel()+(d-p[:, 2])/(rays@pose[2, :3]))
        colors.append(rgb)
        dw.append(vis*(.23+.77*valid))
        cw.append(vis*(.005+.995*clean**3))
    z = consensus(np.array(depths), np.array(dw), .56).reshape(h, w)
    colors = np.array(colors)
    weights = np.array(cw)
    refine_exposure(colors, weights, frames)
    # A positive outlier on a matched ray is more likely to be reflected
    # light than a darker sample. Keep this test relative to local radiance.
    light = colors.mean(2)
    # Estimate a lower envelope robust to a single dark observation.
    floor = np.partition(light, 1, axis=0)[1]
    excess = light - floor
    weights /= 1 + (np.maximum(excess-.01, 0)/.016)**2
    c = consensus(colors, weights[..., None], .031).reshape(h, w, 3)
    # Limit curvature loss from the smoothing pass.
    smooth = blur(z, 1.)
    z = smooth+.55*(smooth-blur(smooth, 1.))
    return z, c


def update(cloud, normals, scale2, K, poses, state):
    frames, uv, z = state
    z, rgb = combine(frames, poses, uv, K, z)
    return poses, z.clip(18, 65), rgb.clip(0, 1)
