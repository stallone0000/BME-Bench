import numpy as np
import cv2


def reconstruct(depth, rgb, K, prior):
    """Backproject prior-aligned measurements and splat into frame zero."""
    h, w = depth.shape[1:]
    y, x = np.indices((h, w))
    rays = np.stack([x, y, np.ones_like(x)], axis=-1)@np.linalg.inv(K).T
    views = []
    for d, c, p in zip(depth, rgb, prior):
        points = (rays*d[..., None]-p[:3, 3])@p[:3, :3]
        image = points@K.T
        ix, iy = np.rint(image[..., :2]/np.maximum(image[..., 2:], 1)).astype(int).transpose(2, 0, 1)
        valid = (d>0)&(ix>=0)&(iy>=0)&(ix<w)&(iy<h)
        view = np.full((h, w, 4), np.nan)
        view[iy[valid], ix[valid]] = np.dstack([points[..., 2], c])[valid]
        views.append(view)
    a = np.nanmedian(views, axis=0)
    z = np.nan_to_num(a[..., 0], nan=np.median(depth[depth>0]))
    return prior, cv2.GaussianBlur(z, (5, 5), 1).clip(18, 65), np.nan_to_num(a[..., 1:])
