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

def background(data):
    """Robust IRLS 2nd-order 3D Cartesian background estimator."""
    center = np.mean(data.pos, axis=0)
    scale = max(float(np.max(np.linalg.norm(data.pos - center, axis=1))), 1e-6)

    def design(pts):
        x = (pts - center) / scale
        return np.column_stack([
            np.ones(len(x)), x[:, 0], x[:, 1], x[:, 2],
            x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2,
            x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2],
        ])

    X = design(data.static_pos)
    Y = data.static
    w = np.ones(len(X), dtype=np.float64)
    coef = np.zeros((10, 3), dtype=np.float64)
    for it in range(15):
        coef, *_ = np.linalg.lstsq(X * w[:, None], Y * w[:, None], rcond=None)
        res = np.linalg.norm(Y - X @ coef, axis=1)
        mad = max(1.4826 * float(np.median(res)), 1e-6)
        r = res / (mad * (2.5 if it < 6 else 4.685))
        if it < 6:
            w = np.where(r <= 1.0, 1.0, 1.0 / np.maximum(r, 1e-12))
        else:
            w = np.where(r < 1.0, (1.0 - r * r) ** 2, 0.0)
            if np.sum(w > 0) < 15:
                w = np.where(r <= 1.0, 1.0, 1.0 / np.maximum(r, 1e-12))
    return np.ascontiguousarray(design(data.pos) @ coef, dtype=np.float64)
