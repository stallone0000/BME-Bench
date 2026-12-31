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
def _quadratics(points):
    x, y, z = points.T
    return np.column_stack((np.ones(len(x)), x, y, z,
                            x*x, y*y, z*z, x*y, x*z, y*z))


def background(data):
    """Robustly fit the unwrapped stationary-tissue offsets."""
    valid = np.isfinite(data.static).all(axis=1) & np.isfinite(data.static_pos).all(axis=1)
    points = data.static_pos[valid]
    if len(points) == 0:
        return np.zeros_like(data.pos)
    center = points.mean(axis=0)
    scale = np.maximum(points.std(axis=0), 1e-12)
    design = _quadratics((points - center) / scale)
    samples = data.static[valid]
    weights = np.ones(len(points))
    for iteration in range(13):
        root = np.sqrt(weights)[:, None]
        coef = np.linalg.lstsq(root * design, root * samples, rcond=1e-10)[0]
        residual = np.linalg.norm(samples - design @ coef, axis=1)
        noise = max(np.median(residual) / 1.54, 0.003)
        cutoff = (3.2 if iteration < 3 else 4.3) * noise
        ratio = residual / cutoff
        if iteration < 3:
            weights = 1 / np.maximum(1, ratio)
        else:
            weights = np.maximum(1 - ratio**2, 0)**2
    return _quadratics((data.pos - center) / scale) @ coef
