import numpy as np
from background import gaussian_smooth_velocity
def unalias_velocity_laplacian_4d(
    vel_mps: np.ndarray,          # (X,Y,Z,T,3)
    venc_mps,                     # same speed units as the input
    spacing_xyz=(1.0, 1.0, 1.0),  # (dx,dy,dz)
    dt=1.0,                       # seconds (or frame spacing)
    temporal_scale=1.0,
):
    """
    De-alias 4D flow velocities by converting to wrapped phase, applying 4D Laplacian unwrapping,
    and converting back to velocity.

    Returns:
    vel_unaliased_mps : np.ndarray same shape as input
    n_wraps           : np.ndarray (X,Y,Z,T,3) integer wrap counts


    """
    vel = np.asarray(vel_mps)
    if vel.ndim != 5 or vel.shape[-1] != 3:
        raise ValueError(f"Expected vel shape (X,Y,Z,T,3), got {vel.shape}")

    venc = np.asarray(venc_mps, dtype=np.float64).reshape(3,)

    X, Y, Z, T, C = vel.shape
    dx, dy, dz = map(float, spacing_xyz)
    dt = float(dt)
    temporal_scale = float(temporal_scale)

    # Principal phase interval [-pi, pi)
    def wrap_pi(phi):
        return (phi + np.pi) % (2.0 * np.pi) - np.pi

    # --- build discrete Laplacian eigenvalues
    wx = 2.0 * np.pi * np.fft.fftfreq(X)  # rad/sample
    wy = 2.0 * np.pi * np.fft.fftfreq(Y)
    wz = 2.0 * np.pi * np.fft.fftfreq(Z)
    wt = 2.0 * np.pi * np.fft.fftfreq(T)

    lam_x = (-4.0 * (np.sin(wx / 2.0) ** 2)) / (dx * dx)
    lam_y = (-4.0 * (np.sin(wy / 2.0) ** 2)) / (dy * dy)
    lam_z = (-4.0 * (np.sin(wz / 2.0) ** 2)) / (dz * dz)
    lam_t = temporal_scale * (-4.0 * (np.sin(wt / 2.0) ** 2)) / (dt * dt)

    lam = (lam_x[:, None, None, None] +
           lam_y[None, :, None, None] +
           lam_z[None, None, :, None] +
           lam_t[None, None, None, :])  # (X,Y,Z,T), <=0, DC=0

    def lap(f):
        F = np.fft.fftn(f, axes=(0, 1, 2, 3))
        return np.fft.ifftn(lam * F, axes=(0, 1, 2, 3)).real

    def inv_lap(g):
        G = np.fft.fftn(g, axes=(0, 1, 2, 3))
        outF = np.zeros_like(G)
        mask = lam != 0.0
        outF[mask] = G[mask] / lam[mask]   # solve Poisson
        return np.fft.ifftn(outF, axes=(0, 1, 2, 3)).real

    two_pi = 2.0 * np.pi

    vel_unaliased = np.empty_like(vel, dtype=np.float32)
    n_wraps = np.empty_like(vel, dtype=np.int32)

    for d in range(3):
        # 1) velocity to principal phase
        phi_w = wrap_pi((np.pi * vel[..., d]) / venc[d]).astype(np.float64)

        # 2) compute Laplacian(true phase) from wrapped phase via sin/cos
        sinw = np.sin(phi_w)
        cosw = np.cos(phi_w)
        lap_true = cosw * lap(sinw) - sinw * lap(cosw)

        # 3) laplacian of wrapped phase
        lap_w = lap(phi_w)

        # 4) n(r) via inverse Laplacian
        n_float = inv_lap(lap_true - lap_w) / two_pi
        n_int = np.rint(n_float).astype(np.int32)

        # 5) unwrap phase and back to velocity
        phi_u = phi_w + two_pi * n_int
        vel_unaliased[..., d] = (phi_u * venc[d] / np.pi).astype(np.float32)
        n_wraps[..., d] = n_int

    return vel_unaliased, n_wraps



def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    """Replace this single-encoding path. See CONTRACT.md."""
    v, _ = unalias_velocity_laplacian_4d(vel[0], venc[0], spacing, dt)
    v = gaussian_smooth_velocity(v, 0.7)
    x, y = np.indices(v.shape[:2]) - (v.shape[0]-1)/2
    v[np.hypot(x, y) * spacing[0] >= radius] = 0
    return v
