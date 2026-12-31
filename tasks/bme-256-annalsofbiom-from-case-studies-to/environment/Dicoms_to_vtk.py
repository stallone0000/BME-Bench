"""Post-decoding portion of the velocity grid pipeline."""
from types import SimpleNamespace
import numpy as np
from background import eddy_current_correction
from utils_registered import reconstruct


def registered(raw, magnitude, radius, spacing):
    velTemp, magTemp = raw.copy(), magnitude.copy()
    args = SimpleNamespace(flip_x=False, flip_y=True, flip_z=False,
                           minus_u=False, minus_v=False, minus_w=True)

    velTemp = np.swapaxes(velTemp, 0, 1)
    magTemp = np.swapaxes(magTemp, 0, 1)

    spatial_axes_to_flip = []
    if args.flip_x: spatial_axes_to_flip.append(0)
    if args.flip_y: spatial_axes_to_flip.append(1)
    if args.flip_z: spatial_axes_to_flip.append(2)

    if spatial_axes_to_flip:
        velTemp = np.flip(velTemp, axis=tuple(spatial_axes_to_flip))
        magTemp = np.flip(magTemp, axis=tuple(spatial_axes_to_flip))

    comp_sign = np.ones(3, dtype=velTemp.dtype)
    if args.minus_u: comp_sign[0] = -1
    if args.minus_v: comp_sign[1] = -1
    if args.minus_w: comp_sign[2] = -1
    velTemp *= comp_sign

    velCopy = velTemp.copy()
    velTemp[..., 0] = velCopy[..., 1]
    velTemp[..., 1] = velCopy[..., 2]
    velTemp[..., 2] = velCopy[..., 0]
    x, y = np.indices(velTemp.shape[:2]) - (velTemp.shape[0]-1)/2
    weights = magTemp.copy()
    weights[np.hypot(x,y)*spacing[0] < radius + 2*spacing[0]] = 0
    v = eddy_current_correction(velTemp, weights, order=2, p=1,
                                mag_threshold=0.1, verbose=False)
    return v, magTemp


def process(raw, magnitude, venc, spacing, dt, radius, sigma):
    pairs = [registered(r, m, radius, spacing) for r,m in zip(raw,magnitude)]
    vel, mag = map(np.stack, zip(*pairs))
    return reconstruct(vel, mag, venc, spacing, float(dt), float(radius), sigma)
