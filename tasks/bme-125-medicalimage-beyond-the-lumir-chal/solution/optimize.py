"""Pairwise MRI registration in a smooth stationary velocity basis."""

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, laplace
from scipy.ndimage import gaussian_filter as gaussian
from scipy.spatial.distance import cdist


def features(img, soft):
    sigma, floor = (1.3, .001) if soft else (2.5, .006)
    mask = (img > 0).astype("f")
    mass = gaussian(mask, sigma).clip(.01)
    avg = gaussian(img, sigma) / mass
    detail = mask * (img / avg.clip(.1) - 1)
    detail /= np.sqrt(gaussian(detail**2, sigma) / mass + floor)
    dist = distance_transform_edt(mask) - distance_transform_edt(1 - mask)
    return np.stack([detail, mask, np.tanh(dist / 3.2)]).astype("f")


def sharpness(img):
    """Interior high-frequency energy relative to foreground intensity."""
    mask = img > 0
    return laplace(img)[binary_erosion(mask)].std() / img[mask].mean()


def velocity_filter(size, spacing, long_waves, strength):
    """Approximate a stationary covariance without reflecting at scan edges."""
    # Gauss-Legendre quadrature on the normalized field of view. Use mean
    # physical extent to set the length scale in mm. Averaging plane waves
    # over directions gives a radial sinc kernel. Include a translation term.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    pts = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    root = np.sqrt(np.einsum("i,j,k->ijk", weights, weights, weights).ravel() / 8)
    radii = cdist(pts, pts) * np.mean(np.multiply(size, spacing)) * .5
    wavelengths = ([160, 185, 220, 270, 350] if long_waves
                   else [115, 125, 140, 165, 200, 260, 340])
    kernel = .5 + np.mean([np.sinc(2 * radii / w) for w in wavelengths], 0)
    eig, modes = np.linalg.eigh(root[:, None] * kernel * root)
    keep = eig > 1.e-8
    modes = modes[:, keep].astype("f")
    precision = (1 / eig[keep]).astype("f")

    # Interpolate the modes onto voxel centers. Apply the three small
    # matrices separately so the dense voxel covariance is never allocated.
    basis = []
    inverse = np.linalg.inv(np.polynomial.legendre.legvander(nodes, 7))
    for n in size:
        x = (np.arange(n) + .5) * 2 / n - 1
        b = np.polynomial.legendre.legvander(x, 7)
        basis.append((b @ inverse / np.sqrt(weights * n / 2)).astype("f"))

    def transform(x, expand=False):
        for axis, q in enumerate(basis, 1):
            rows = np.moveaxis(x, axis, -1)
            x = np.moveaxis(rows @ (q.T if expand else q), -1, axis)
        return x

    def solve(load, stiffness, tau):
        reg = stiffness * precision * strength
        smooth = 1 / (tau + reg)
        coeff = transform(load.numpy()).reshape(3, -1) @ modes
        data = (coeff * smooth) @ modes.T
        return torch.from_numpy(transform(data.reshape(3, 8, 8, 8), expand=True))

    return solve


def curvature_rms(v, mask):
    """Axial curvature in voxel units per squared fractional field of view."""
    u = v.numpy()
    energy = []
    for axis, n in enumerate(u.shape[1:], 1):
        slope = np.gradient(u, axis=axis) * n
        second = np.gradient(slope, axis=axis) * n
        energy.append(np.mean(second[:, mask] ** 2))
    return np.sqrt(np.mean(energy))


def intensity_change(scans, warp, v):
    """Check for a coherent residual within the common foreground."""
    pair = np.stack([a / a[a > 0].mean() for a in scans])
    mask = np.stack([a > 0 for a in scans])
    src = torch.from_numpy(np.stack([pair, mask], axis=1))
    half = torch.stack([-v, v]) / 8
    for _ in range(2):
        half = half + warp(half, half)
    f, m = warp(src, half)
    residual = (f[0] - m[0]) * (f[1] * m[1] > .9)
    return np.abs(gaussian(residual.numpy(), 1.5)).max() > .16


def align(model, fixed, moving, spacing):
    size = fixed.shape[2:]
    scans = [t[0, 0].numpy() for t in (fixed, moving)]
    # A low-intensity halo makes binary contours unreliable and can
    # depress the Laplacian even when the tissue resolution is unchanged.
    foreground = [img[img > 0] for img in scans]
    soft = any(np.mean(a < .12 * a.mean()) > .04 for a in foreground)
    sharp = np.array([sharpness(img) for img in scans])
    mismatch = not soft and sharp.min() < .8 * sharp.max()
    if mismatch:
        # Match resolution before local contrast normalization.
        j = sharp.argmax()
        scans[j] = gaussian(scans[j], .5) * (scans[j] > 0)
    desc = np.stack([features(img, soft) for img in scans])
    strength = 3e-7 if soft else (2e-7 if mismatch else 7e-7)
    solve = velocity_filter(size, spacing, mismatch, strength)
    fine = (16, (1., .08, .05)) if soft else (12, (1., .3, .1))
    variance = .04 if soft else .25
    warp = model.transformer

    def center(t):
        return torch.nonzero(t[0, 0]).float().mean(0)

    shift = center(moving) - center(fixed)
    v = shift[:, None, None, None].expand(3, *size).contiguous()
    for blur, steps, w, stiffness, tau in [
        (1.25, 9, (1., 1.3, 1.4), 10., .016),
        (.60, 8, (1., .8, .3), 30., .07),
        (.15, *fine, 24., .08),
    ]:
        # In a smoothly moving brain, a focal intensity change may otherwise
        # introduce spurious high-frequency deformation in the last stage.
        if blur < .3 and not soft and not mismatch:
            if curvature_rms(v, desc[0, 1] > 0) < 10 and intensity_change(scans, warp, v):
                solve = velocity_filter(size, spacing, True, 3e-7)
                w = (1., .12, .06)
                steps = 16
        images = torch.from_numpy(gaussian(desc, (0, 0, blur, blur, blur)))
        weight = torch.tensor(w)[:, None, None, None]
        for _ in range(steps):
            # Opposite half-time pulls into a common material frame.
            half = torch.stack([-v, v]) / 8
            for _ in range(2):
                half = half + warp(half, half)
            left, right = warp(images, half) * weight
            grad = torch.stack(torch.gradient(.5 * (left + right), dim=(1, 2, 3)))
            err = left - right
            robust = torch.rsqrt(1 + err**2 / variance)
            # Damped normal equations for the midpoint linearization.
            base = v
            for _ in range(3):
                residual = err - (grad * (v - base)[:, None]).sum(0)
                force = (grad * (residual * robust)).sum(1)
                delta = solve(tau * v + force, stiffness, tau) - v
                cost = ((grad * delta[:, None]).sum(0).square() * robust).sum()
                alpha = torch.clamp(tau * delta.square().sum() / (cost + 1.e-10), .08, 1.)
                v = v + alpha * delta
    return v[None]
