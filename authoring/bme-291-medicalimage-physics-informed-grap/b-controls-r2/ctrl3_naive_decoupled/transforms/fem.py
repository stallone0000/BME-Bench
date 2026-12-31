"""CPU neighborhood operators. Edges are grouped by evaluation node."""
import numpy as np


def scatter(values, index, dim, reduce):
    assert dim == 0 and reduce == "mean"
    return values.reshape(-1, 13, *values.shape[1:]).mean(axis=1)


def compute_jacobian(pos, edge_index, field):
    field_diff = field[edge_index[1]] - field[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    jacobian = scatter(
        (field_diff / pos_distance)[:, :, None] * (pos_diff / pos_distance)[:, None, :],
        edge_index[0],
        dim=0,
        reduce="mean",
    )

    return jacobian


def compute_laplacian(pos, edge_index, jacobian):
    jacobian_diff = jacobian[edge_index[1]] - jacobian[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    laplacian = np.sum(
        scatter(
            (jacobian_diff / pos_distance[:, :, None])
            * (pos_diff / pos_distance)[:, None, :],
            edge_index[0],
            dim=0,
            reduce="mean",
        ),
        axis=-1,
    )

    return laplacian


# --- implementation ---
def reconstruct(data, corrected):
    n = data.pos.shape[0]
    A = data.axes
    V0, V1 = float(data.venc), float(data.high)
    # Naive dual-VENC unwrap in scanner frame ignoring t, alpha, beta, b, g
    m0 = corrected[:, 0, :]
    m1 = corrected[:, 1, :]
    ok0 = np.all(np.isfinite(m0), axis=1) & (~data.wall)
    ok1 = np.all(np.isfinite(m1), axis=1) & (~data.wall)

    # Initial parabolic local profile
    r2 = np.sum(data.uv ** 2, axis=1)
    om = np.maximum(1.0 - r2, 0.0)
    u_loc = np.zeros((n, 3), dtype=np.float64)
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        u_loc[mk, 2] = (data.flux / np.sum(data.area[mk] * om[mk])) * om[mk]
    u_loc[:, 0] = data.slope[:, 0] * u_loc[:, 2]
    u_loc[:, 1] = data.slope[:, 1] * u_loc[:, 2]
    v_ref = u_loc @ A.T

    # Unwrap ch1 around v_ref, then ch0 around ch1/v_ref
    v_est = np.zeros((n, 3), dtype=np.float64)
    w_est = np.zeros(n, dtype=np.float64)
    for idx in np.where(ok1)[0]:
        k1 = np.round((v_ref[idx] - m1[idx]) / (2.0 * V1))
        u1 = m1[idx] + 2.0 * V1 * k1
        v_est[idx] += u1
        w_est[idx] += 1.0
    for idx in np.where(ok0)[0]:
        ref = v_est[idx] if w_est[idx] > 0 else v_ref[idx]
        k0 = np.round((ref - m0[idx]) / (2.0 * V0))
        u0 = m0[idx] + 2.0 * V0 * k0
        v_est[idx] += 2.0 * u0
        w_est[idx] += 2.0

    obs = w_est > 0
    v_obs_loc = np.zeros((n, 3), dtype=np.float64)
    v_obs_loc[obs] = (v_est[obs] / w_est[obs, None]) @ A

    # Fit simple smooth basis in (u, v, z) with wall=0 and flux enforcement
    a1, a2 = data.uv[:, 0], data.uv[:, 1]
    zt = data.z[data.section] / 0.012
    Bz = np.column_stack([np.ones(n), zt, zt**2, zt**3])
    Phi = np.column_stack([om, om * r2, om * a1, om * a2, om * (a1**2 - a2**2), om * 2 * a1 * a2])
    X = (Phi[:, :, None] * Bz[:, None, :]).reshape(n, -1)
    Xo = X[obs]
    reg = 1e-2 * np.eye(X.shape[1])
    u_fit = np.zeros((n, 3), dtype=np.float64)
    for c in range(3):
        coef = np.linalg.solve(Xo.T @ Xo + reg, Xo.T @ v_obs_loc[obs, c])
        u_fit[:, c] = X @ coef
    u_fit[data.wall] = 0.0

    # Enforce exact section flux
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        q_cur = np.sum(data.area[mk] * u_fit[mk, 2])
        q_base = np.sum(data.area[mk] * om[mk])
        u_fit[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]

    spd = np.linalg.norm(u_fit, axis=1)
    mx = float(np.max(spd))
    if mx > 2.49:
        u_fit *= 2.49 / mx
        for k in range(len(data.z)):
            mk = (data.section == k) & (~data.wall)
            q_cur = np.sum(data.area[mk] * u_fit[mk, 2])
            q_base = np.sum(data.area[mk] * om[mk])
            u_fit[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]
    return np.asarray(u_fit @ A.T, dtype=np.float64)
