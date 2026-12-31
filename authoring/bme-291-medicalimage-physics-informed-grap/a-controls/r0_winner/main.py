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
def _quadratic_features(points):
    x, y, z = points.T
    return np.column_stack((np.ones(len(x)), x, y, z,
                            x*x, x*y, x*z, y*y, y*z, z*z))


def background(data):
    """Fit a shared quadratic drift using robust stationary-tissue residuals."""
    valid = np.isfinite(data.static).all(axis=1) & np.isfinite(data.static_pos).all(axis=1)
    points, samples = data.static_pos[valid], data.static[valid]
    if not len(points):
        return np.zeros_like(data.pos)

    center = points.mean(axis=0)
    scale = np.maximum(points.std(axis=0), 1e-12)
    design = _quadratic_features((points - center) / scale)
    evaluation = _quadratic_features((data.pos - center) / scale)
    if len(points) < design.shape[1]:
        design = design[:, :4]
        evaluation = evaluation[:, :4]

    coeff = np.linalg.lstsq(design, samples, rcond=1e-9)[0]
    best = np.median(np.linalg.norm(design @ coeff - samples, axis=1))
    subset_size = design.shape[1] + 5
    if len(points) > subset_size and best > 1e-12:
        rng = np.random.default_rng(5703)
        for _ in range(36):
            subset = rng.choice(len(points), subset_size, replace=False)
            candidate = np.linalg.lstsq(design[subset], samples[subset], rcond=1e-9)[0]
            score = np.median(np.linalg.norm(design @ candidate - samples, axis=1))
            if score < best:
                coeff, best = candidate, score

    for _ in range(8):
        residual = np.linalg.norm(design @ coeff - samples, axis=1)
        noise = max(np.median(residual) / 1.538, 1e-12)
        weight = np.maximum(1.0 - (residual / (4.8 * noise))**2, 0.0)
        if np.count_nonzero(weight) < design.shape[1]:
            break
        coeff = np.linalg.lstsq(design * weight[:, None],
                                samples * weight[:, None], rcond=1e-9)[0]
    return evaluation @ coeff
