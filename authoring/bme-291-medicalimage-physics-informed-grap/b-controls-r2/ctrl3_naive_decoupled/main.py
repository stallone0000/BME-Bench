"""Steady flow reconstruction and graph diagnostics."""
import numpy as np
from transforms.fem import compute_jacobian, compute_laplacian

rho = 1060  # density [kg/m^3]
mu = 0.004  # dynamic viscosity [kg/m/s]


def compute_wss(jacobian, surface_normal):
    return mu * project_onto_plane(
        (jacobian @ surface_normal[..., None]).squeeze(), surface_normal
    )


def project_onto_plane(vector, normal):
    normal = normal / np.clip(
        np.linalg.norm(normal, axis=-1, keepdims=True), 1e-16, None
    )

    return vector - np.sum(vector * normal, axis=-1, keepdims=True) * normal


def compute_continuity_residual(jacobian):
    return np.sum(jacobian.diagonal(axis1=1, axis2=2), axis=-1)


def compute_momentum_residual(data, jacobian, velocity_field):
    laplacian = compute_laplacian(data.pos, data.edge_index, jacobian)

    return (
        rho * (jacobian @ velocity_field[..., None]).squeeze() - mu * laplacian
    )  # steady flow, pressure gradient (ε)


def diagnostics(data, velocity):
    jac = compute_jacobian(data.pos, data.edge_index, velocity)
    return (compute_continuity_residual(jac),
            compute_momentum_residual(data, jac, velocity),
            compute_wss(jac[data.wall], data.normal[data.wall]))


def estimate(data):
    from transforms.fem import reconstruct
    offset = background(data)
    if offset.dtype != np.float64 or offset.shape != data.pos.shape or not np.isfinite(offset).all():
        raise ValueError("background")
    velocity = reconstruct(data, data.measure - offset[:, None, :])
    if velocity.shape != data.pos.shape or not np.isfinite(velocity).all():
        raise ValueError("velocity")
    return velocity, *diagnostics(data, velocity)


# --- implementation ---
def _poly2_design(pos, center, scale):
    q = (pos - center) / scale
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    return np.column_stack([
        np.ones_like(x), x, y, z,
        x * x, y * y, z * z,
        x * y, x * z, y * z,
    ])


def background(data):
    """Robust IRLS degree-2 polynomial background estimator."""
    center = np.mean(data.pos, axis=0)
    scale = max(float(np.max(np.linalg.norm(data.pos - center, axis=1))), 1e-3)
    X_s = _poly2_design(data.static_pos, center, scale)
    Y = data.static
    X_l = _poly2_design(data.pos, center, scale)
    # Vector-wise Huber / Tukey IRLS
    w = np.ones(len(Y), dtype=np.float64)
    beta = np.zeros((10, 3), dtype=np.float64)
    for it in range(18):
        Xw = X_s * w[:, None]
        A = Xw.T @ X_s + 1e-10 * np.eye(10)
        beta = np.linalg.solve(A, Xw.T @ Y)
        res = np.linalg.norm(Y - X_s @ beta, axis=1)
        med = float(np.median(res))
        mad = max(1.4826 * float(np.median(np.abs(res - med))), 1e-4)
        u = res / (3.5 * mad)
        if it < 6:
            w = 1.0 / np.maximum(1.0, res / (1.5 * mad))
        else:
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 1e-8)
    out = np.asarray(X_l @ beta, dtype=np.float64)
    return out
