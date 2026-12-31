
from tracking import sample, project, blur, basis


def consensus(a, weights, tau):
    center = np.median(a, axis=0)
    for _ in range(3):
        wt = weights/(1+((a-center)/tau)**2)
        center = (a*wt).sum(0)/np.maximum(wt.sum(0), 1e-12)
    return center


def combine(frames, poses, uv, K, dep):
    h, w = dep.shape
    rays = np.column_stack([uv.reshape(-1, 2), np.ones(h*w)])
    points = rays*dep.reshape(-1, 1)
    depths, colors, dw, cw = [], [], [], []
    for f, pose in zip(frames, poses):
        p, xy = project(points, pose, K)
        data = np.dstack([f['image'][..., 0], f['rgb'], f['valid'], f['clean']]).astype('f')
        d, r, g, b, valid, clean = sample(data, xy).T
        drift = f['drift']
        d = d/(1+d*(basis(*(p[:, :2]/p[:, 2:]).T)@drift)/1600)
        rgb = (np.stack([r, g, b], 1)-f['offset'])/f['gain']
        vis = (xy[:, 0]>=0)&(xy[:, 0]<=w-1)&(xy[:, 1]>=0)&(xy[:, 1]<=h-1)
        depths.append(dep.ravel()+(d-p[:, 2])/(rays@pose[2, :3]))
        colors.append(rgb)
        dw.append(vis*(.23+.77*valid))
        cw.append(vis*(.005+.995*clean**3))
    z = consensus(np.array(depths), np.array(dw), .56).reshape(h, w)
    colors = np.array(colors)
    weights = np.array(cw)
    # Bright reflections have a one-sided tail. Estimate the illumination
    # pedestal between views on matching rays before averaging radiance.
    center = np.median(colors, axis=0)
    residual = (colors-center).mean(2)
    correction = np.median(residual.clip(-.05, .05), axis=1)
    colors -= (correction-correction[0])[:, None, None]
    c = consensus(colors, weights[..., None], .031).reshape(h, w, 3)
    # Limit curvature loss from the smoothing pass.
    smooth = blur(z, 1.)
    z = smooth+.55*(smooth-blur(smooth, 1.))
    return z, c


def update(cloud, normals, scale2, K, poses, state):
    frames, uv, z = state
    z, rgb = combine(frames, poses, uv, K, z)
    return poses, z.clip(18, 65), rgb.clip(0, 1)
