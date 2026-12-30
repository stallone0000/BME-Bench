# Control 4: strong-competent-baseline (joint brightness-constancy + additive warp,
# slice-history inversion, full packet rotations/translations/gains, smooth receive bias,
# shared phase B, Huber robust loss, cavity prior, and exact trilinear inverse f).
import ctypes
from pathlib import Path
import numpy as np
from scipy.fft import idct
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api="blas")

    aff = affine_pre_to_post_mm(parameters, centre)
    inv_aff = np.linalg.inv(aff)
    shape = pre.shape[1:]
    h = np.asarray(spacing, dtype=np.float64)
    idx = np.indices(shape).transpose(1, 2, 3, 0)
    grid = idx * h
    initial = grid @ (inv_aff[:3, :3] - np.eye(3)).T + inv_aff[:3, 3]

    mask = (post[0] > 0) & (follow == 0)
    cavity = idx[follow == 4]
    if len(cavity):
        r = (idx - cavity.mean(0)) * h
        initial = initial + 0.16 * r * np.exp(-np.sum(r * r, -1, keepdims=True) / (2.0 * 18.0 ** 2))

    # Undo slice-history readout response in exact scan order
    y = post.astype(np.float64)
    for m, rho in enumerate((0.28, 0.34)):
        a = np.moveaxis(y[m], 2 - m, 0)[:: 1 - 2 * m]
        a[1:] -= rho * a[:-1].copy()
        a /= 1.0 - rho
    y = np.ascontiguousarray(y[:, mask].T)
    indices = np.ascontiguousarray(idx[mask], dtype=np.int32)
    step = 37.0 * np.sqrt(4.0 / max(len(y), 1))
    shifts = np.zeros((8, 7))
    coeff = np.stack([spline_filter(np.pad(i.astype(np.float64), 6, mode="edge"), mode="nearest") for i in pre])

    lib = ctypes.CDLL(str(Path(__file__).with_name("strong_bc.so")))
    loss_fn = lib.strong_bc_loss
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    loss_fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] + [ptr] * 3 + [iptr] + [ptr] * 6
    loss_fn.restype = ctypes.c_double
    pred = np.empty_like(y)
    initial_c = np.moveaxis(initial, -1, 0)

    def pose_matrix(shift):
        w = shift[:, 4:] / 31.0
        perturb = 1e-5 * np.eye(3)
        all_w = w[:, None, :] + np.vstack((np.zeros(3), perturb, -perturb))
        rot = Rotation.from_rotvec(all_w.reshape(-1, 3)).as_matrix().reshape(8, 7, 9)
        return np.column_stack((shift[:, :3], 0.04 * shift[:, 3], rot[:, 0])), (rot[:, 1:4] - rot[:, 4:]) / (62e-5)

    def transform(v, maps):
        for axis, m_mat in enumerate(maps, 1):
            v = np.moveaxis(v, axis, -1) @ m_mat
            v = np.moveaxis(v, -1, axis)
        return v

    spectrum = None
    for count, scale, length, budget in [(6, 0.085, 10.0, 35), (10, 0.025, 6.5, 50)]:
        count = min(count, min(shape))
        basis = [idct(np.eye(n)[:count], axis=1, norm="ortho") for n in shape]
        adj = [b.T for b in basis]
        k = np.indices((count,) * 3).transpose(1, 2, 3, 0) * np.pi / (h * shape)
        k2 = (k * k).sum(-1)
        penalty = np.stack(
            [0.0006 * (0.0008 + (length ** 2 * k2) ** 6)] * 3
            + [0.0008 * (0.006 + (13.0 ** 2 * k2) ** 2)] * 2
            + [0.0005 * (0.003 + (6.0 ** 2 * k2) ** 5)]
        )
        precon = 1.0 / np.sqrt(0.0006 + penalty)
        start = np.zeros_like(precon)
        if spectrum is not None:
            n = spectrum.shape[-1]
            start[:, :n, :n, :n] = spectrum

        def center(a):
            v = a.reshape(2, 4, 7)
            return (v - v.mean(1, keepdims=True)).reshape(8, 7)

        def objective(x):
            z = x[:-56].reshape(start.shape) * precon
            shift = center(x[-56:]) * step
            pose, deriv = pose_matrix(shift)
            v = np.ascontiguousarray(transform(z, basis))
            v[:3] += initial_c
            gradient = np.zeros_like(v)
            dp = np.zeros_like(pose)
            energy = loss_fn(*shape, len(y), scale, h, centre, coeff, indices, y, pose, v, gradient, dp, pred)
            energy += 0.5 * (penalty * z * z).sum()
            dw = np.einsum("ijk,ik->ij", deriv, dp[:, 4:])
            ds = np.column_stack((dp[:, :3], 0.04 * dp[:, 3], dw))
            grad = (transform(gradient, adj) + penalty * z) * precon
            return energy, np.r_[grad.ravel(), (center(ds) * step).ravel()]

        x0 = np.r_[(start / precon).ravel(), (shifts / step).ravel()]
        ans = minimize(objective, x0, method="L-BFGS-B", jac=True, options=dict(maxiter=budget, maxcor=7, ftol=1e-10))
        spectrum = ans.x[:-56].reshape(start.shape) * precon
        shifts = center(ans.x[-56:]) * step

    g = np.moveaxis(initial_c + transform(spectrum[:3], basis), 0, -1)
    g = np.clip(g, -16.0, 16.0)
    f = -g
    for _ in range(10):
        coords = np.moveaxis(idx + f / h, -1, 0)
        f = -np.stack([map_coordinates(a, coords, order=1, mode="nearest") for a in np.moveaxis(g, -1, 0)], -1)
    return f, g
