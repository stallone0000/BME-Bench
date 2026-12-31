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
    """Naive OLS quadratic fit (no outlier rejection)."""
    p_ref = data.pos.mean(axis=0)
    p_scale = max(float(np.std(data.pos)), 1e-3)

    def design(pts):
        d = (pts - p_ref) / p_scale
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        return np.column_stack([np.ones(len(pts)), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])

    coef = np.linalg.lstsq(design(data.static_pos), data.static, rcond=None)[0]
    return np.ascontiguousarray(design(data.pos) @ coef, dtype=np.float64)
