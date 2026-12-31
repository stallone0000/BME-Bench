import numpy as np
from scipy.ndimage import gaussian_filter
def _poly_exponent_list_3d(order):
    """Return list of exponent triplets (i,j,k) for 3D polynomial up to given total order."""
    exps = []
    for total in range(order+1):
        for i in range(total+1):
            for j in range(total - i + 1):
                k = total - i - j
                exps.append((i, j, k))
    return exps

def _build_design_matrix(coords, exps):
    """
    coords: (N,3) array of normalized coordinates (x,y,z)
    exps: list of (i,j,k)
    returns: B of shape (N, num_basis)
    """
    N = coords.shape[0]
    B = np.empty((N, len(exps)), dtype=np.float64)
    x = coords[:,0]; y = coords[:,1]; z = coords[:,2]
    for col, (i,j,k) in enumerate(exps):
        # compute x**i * y**j * z**k
        B[:, col] = (x**i) * (y**j) * (z**k)
    return B


def eddy_current_correction(vel, #(nx,ny,nz,nt,3)
                            mag, #(nx,ny,nz,nt)
                            order=4, #polynomial order
                            p=2, #exponent for SD weighting based on paper p=2
                            reg=1e-6, #Tikhonov regularization
                            mag_threshold=None,
                            verbose=True):
    """
    Apply weighted higher-order polynomial correction to time-resolved 3D velocity field.
    Returns:
      vel_corr: corrected velocity array (same shape as vel)
    """
    # Validate shapes
    assert vel.ndim == 5 and vel.shape[4] == 3, "vel must be (nx,ny,nz,nt,3)"
    nx, ny, nz, nt, _ = vel.shape
    if mag.ndim == 4:
        pass
    elif mag.ndim == 3:
        mag = np.repeat(mag[..., None], nt, axis=3)
    else:
        raise ValueError("mag must be 3D or 4D (nx,ny,nz,nt)")

    # 1) compute temporal SD of velocity per voxel (use magnitude of velocity vector)
    #    SDv(x,y,z) = std_t( |v|(x,y,z,t) )
    vel_mag = np.linalg.norm(vel, axis=4)  # (nx,ny,nz,nt)
    SDv = np.std(vel_mag, axis=3, ddof=0)  # (nx,ny,nz)

    # 2) build weighting map w(x,y,z,t) = m(x,y,z,t) * (1 / (SDv(x,y,z) ** p))
    eps = 1e-8
    inv_SDv_p = 1.0 / (np.maximum(SDv, eps) ** p)  # (nx,ny,nz)
    w = mag * inv_SDv_p[..., None]  # (nx,ny,nz,nt)

    # Magnitude threshold: zero-out weights for very low mean mag voxels, only if there are very low values
    if mag_threshold is not None:
        mean_mag = np.mean(mag, axis=3)
        low_mask = mean_mag < mag_threshold
        w[low_mask, :] = 0.0

    # Flatten voxel grid (we perform fit in spatial domain, using all voxels)
    X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    coords = np.stack((X.ravel(), Y.ravel(), Z.ravel()), axis=1).astype(np.float64)  # (N,3)
    N = coords.shape[0]

    # Normalize coords to [-1,1] to improve numerical conditioning
    coords_min = coords.min(axis=0)
    coords_max = coords.max(axis=0)
    denom = coords_max - coords_min
    denom[denom == 0] = 1.0
    coords_norm = (coords - coords_min) / denom * 2.0 - 1.0  # -> [-1,1]

    exps = _poly_exponent_list_3d(order)
    B = _build_design_matrix(coords_norm, exps)  # (N, nb)

    # Precompute weights summed over time, because fit is spatial:
    # the weighted fit is computed for each time frame using w(x,y,z,t) and v(x,y,z,t).
    nb = B.shape[1]
    vel_corr = np.copy(vel)

    # Precompute B^T once (it's same for all frames)
    Bt = B.T  # (nb, N)

    # Flatten w and v spatially for each t
    for t in range(nt):
        if verbose and (t % max(1, nt//5) == 0):
            print(f"  Fitting frame {t+1}/{nt} ...")
        wt = w[..., t].ravel()  # (N,)
        vt_x = vel[..., t, 0].ravel()
        vt_y = vel[..., t, 1].ravel()
        vt_z = vel[..., t, 2].ravel()

        # Only use voxels with non-zero weight
        nz_idx = wt > 0
        if nz_idx.sum() < nb:
            # not enough equations; skip correction for this frame
            if verbose:
                print(f"    Warning: insufficient weighted voxels ({nz_idx.sum()}) for fitting (need >= {nb}). Skipping frame.")
            continue

        W_sqrt = np.sqrt(wt[nz_idx])  # shape (M,)
        # Form weighted design and targets
        B_w = (B[nz_idx, :].T * W_sqrt).T  # (M, nb)
        yx = vt_x[nz_idx] * W_sqrt
        yy = vt_y[nz_idx] * W_sqrt
        yz = vt_z[nz_idx] * W_sqrt

        # Solve (B_w^T B_w + reg I) a = B_w^T y
        Nmat = B_w.T.dot(B_w)

        # regularize
        Nmat.flat[::nb+1] += reg
        rhs_x = B_w.T.dot(yx)
        rhs_y = B_w.T.dot(yy)
        rhs_z = B_w.T.dot(yz)
        try:
            a_x = np.linalg.solve(Nmat, rhs_x)
            a_y = np.linalg.solve(Nmat, rhs_y)
            a_z = np.linalg.solve(Nmat, rhs_z)
        except np.linalg.LinAlgError:
            # fallback to least-squares
            a_x, _, _, _ = np.linalg.lstsq(B_w, yx, rcond=None)
            a_y, _, _, _ = np.linalg.lstsq(B_w, yy, rcond=None)
            a_z, _, _, _ = np.linalg.lstsq(B_w, yz, rcond=None)

        # Evaluate fitted polynomial at all voxels and subtract from vel[...,t,:]
        fitted_all_x = B.dot(a_x).reshape((nx, ny, nz))
        fitted_all_y = B.dot(a_y).reshape((nx, ny, nz))
        fitted_all_z = B.dot(a_z).reshape((nx, ny, nz))

        vel_corr[..., t, 0] = vel[..., t, 0] - fitted_all_x
        vel_corr[..., t, 1] = vel[..., t, 1] - fitted_all_y
        vel_corr[..., t, 2] = vel[..., t, 2] - fitted_all_z

    if verbose:
        print("Eddy current correction completed.")
    return vel_corr


def gaussian_smooth_velocity(vel, sigma=1.0):
    vel_sm = np.zeros_like(vel)
    nx, ny, nz, nt, _ = vel.shape
    for t in range(nt):
        for d in range(3):
            vel_sm[..., t, d] = gaussian_filter(
                vel[..., t, d],
                sigma=sigma,
                mode='nearest'
            )
    return vel_sm
