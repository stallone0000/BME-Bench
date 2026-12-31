"""Fixed virtual endoscope. Transform a complete disc lattice into a novel view."""
import numpy as np
import torch
from geometry import (get_pointcloud, depth_to_normal, setup_camera,
                      transform_to_frame)


def lift(depth, rgb, K):
    h, w = depth.shape
    z = torch.tensor(depth, dtype=torch.float32)[None]
    c = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1)
    camera = setup_camera(w, h, K, np.eye(4))
    normals, _ = depth_to_normal(camera, z)
    cloud, scale2 = get_pointcloud(c, z, K, torch.eye(4), compute_mean_sq_dist=True)
    return cloud.reshape(h, w, 6).numpy(), normals.numpy(), scale2.reshape(h, w).numpy()


def render(depth, rgb, K, query):
    h, w = depth.shape
    cloud, n, s2 = lift(depth, rgb, K)
    params = dict(means3D=torch.from_numpy(cloud.reshape(-1, 6)[:, :3]),
                  cam_unnorm_rots=torch.Tensor(query[:4])[None, :, None],
                  cam_trans=torch.Tensor(query[4:])[None, :, None])
    points, pose = transform_to_frame(params, 0, False, False)
    p = points.numpy().astype(float)
    n = n.reshape(-1, 3).astype(float) @ pose.numpy()[:3, :3].T
    uv = (p @ K.T)[:, :2] / p[:, 2:]
    row, col = np.mgrid[-2:3, -2:3]
    x, y = (np.floor(uv + .5).astype(int).T[:, :, None] +
            np.array([col.ravel(), row.ravel()])[:, None, :])
    i, j = np.nonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    x, y = x[i, j], y[i, j]
    pix = y*w + x
    rays = np.stack([(x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones(len(i))], 1)
    den = (rays*n[i]).sum(1)
    z = (n[i]*p[i]).sum(1) / np.where(den < -.05, den, 1)
    dist2 = ((z[:, None]*rays - p[i])**2).sum(1)
    alpha = .8*np.exp(-dist2/(2*.65**2*s2.ravel()[i]))
    good = (den < -.05) & (z > 0) & (alpha > .001)
    pix, z, alpha, i = (v[good] for v in (pix, z, alpha, i))
    order = np.lexsort((i, z, pix))
    pix, z, alpha, i = (v[order] for v in (pix, z, alpha, i))
    # Segmented exclusive product in log space
    prefix = np.r_[0., np.log1p(-alpha).cumsum()][:-1]
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(pix) != 0],
                                            np.arange(len(i)), 0))
    weights = alpha * np.exp(prefix-prefix[starts])
    def accumulate(a):
        return np.bincount(pix, weights*a, minlength=h*w)
    mass = accumulate(1)
    values = np.column_stack([z, n[i], cloud.reshape(-1, 6)[i, 3:]])
    out = np.column_stack([accumulate(v) for v in values.T])/np.maximum(mass[:, None], 1e-12)
    out[:, 1:4] /= np.maximum(np.linalg.norm(out[:, 1:4], axis=1, keepdims=True), 1e-12)
    return out.reshape(h, w, 7), mass.reshape(h, w)
