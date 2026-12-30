"""Control 3: Decoupled static/linear solver (valid AST & exact subject_maps,
but ignores SMS mixing, delayed venous drainage, nonlinear adaptation, and slab faults)."""
from pathlib import Path

HELPER_CODE = r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve

def build_maps_exact(scan, tuning):
    xy, sigma, gaze = scan["xy"], scan["sigma"], scan["gaze"]
    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    gx, gy = xx.ravel(), yy.ravel()
    cx = gaze[:, None, 0] + xy[None, :, 0]
    cy = gaze[:, None, 1] + xy[None, :, 1]
    d2 = (gx[None, None, :] - cx[:, :, None]) ** 2 + (gy[None, None, :] - cy[:, :, None]) ** 2
    d2 -= d2.min(axis=-1, keepdims=True)
    kern = np.exp(-d2 / (2.0 * sigma[None, :, None] ** 2))
    g = kern / kern.sum(axis=-1, keepdims=True)
    J, V = gaze.shape[0], xy.shape[0]
    M = np.empty((J, V, 128), dtype=np.float64)
    M[:, :, :64] = g * tuning[None, :, 0:1]
    M[:, :, 64:] = g * tuning[None, :, 1:2]
    return np.ascontiguousarray(M)

def calibrate_static(localizer):
    xy, sigma, group = localizer["xy"], localizer["sigma"], localizer["group"]
    gaze, known = localizer["gaze"], localizer["known"]
    run = localizer["runs"][0]
    V, E = len(sigma), len(run["slot"])
    idx = np.where(run["keep"])[0]
    Qz, _ = np.linalg.qr(run["z"][idx])
    y_obs = run["y"][idx]
    y_proj = y_obs - Qz @ (Qz.T @ y_obs)

    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    gx, gy = xx.ravel(), yy.ravel()
    j = run["options"][0, run["look"]]
    cx = gaze[j, 0][:, None] + xy[None, :, 0]
    cy = gaze[j, 1][:, None] + xy[None, :, 1]
    d2 = (gx[None, None, :] - cx[:, :, None]) ** 2 + (gy[None, None, :] - cy[:, :, None]) ** 2
    d2 -= d2.min(axis=-1, keepdims=True)
    kern = np.exp(-d2 / (2.0 * sigma[None, :, None] ** 2))
    g_ev = kern / kern.sum(axis=-1, keepdims=True)
    U_ev = known[run["slot"]]
    phi0 = np.einsum("evp,ep->ev", g_ev, U_ev[:, :64])
    phi1 = np.einsum("evp,ep->ev", g_ev, U_ev[:, 64:])

    W = np.zeros((V, 2), dtype=np.float64)
    h = run["h"]
    for v in range(V):
        hv = h[group[v]][idx]
        Xv = np.stack([hv @ phi0[:, v], hv @ phi1[:, v]], axis=-1)
        Xp = Xv - Qz @ (Qz.T @ Xv)
        W[v] = np.linalg.lstsq(Xp, y_proj[:, v], rcond=None)[0]
    return np.ascontiguousarray(np.clip(W, -1.9, 1.9))

def recover_static(scan, maps):
    group, cov, noise = scan["group"], scan["cov"], scan["noise"]
    runs = scan["runs"]
    R, V = len(runs), maps.shape[1]
    N = len(runs[0]["slot"])
    B = int(runs[0]["epoch"].max()) + 1
    K = runs[0]["options"].shape[0]
    cov_inv = cho_solve(cho_factor(cov), np.eye(128))
    inv_v = 1.0 / (noise * noise)

    # First estimate event amplitudes b_hat[r, e, v] per run by linear OLS ignoring mixing/drainage/adaptation
    b_runs = []
    for r in range(R):
        run = runs[r]
        idx = np.where(run["keep"])[0]
        Qz, _ = np.linalg.qr(run["z"][idx])
        y_obs = run["y"][idx]
        y_proj = y_obs - Qz @ (Qz.T @ y_obs)
        b_hat = np.zeros((N, V), dtype=np.float64)
        for g in range(run["h"].shape[0]):
            gi = np.where(group == g)[0]
            if not len(gi):
                continue
            Hg = run["h"][g][idx]
            Hp = Hg - Qz @ (Qz.T @ Hg)
            # Ridge regression per voxel
            A_mat = Hp.T @ Hp + 1e-2 * np.eye(N)
            b_hat[:, gi] = np.linalg.solve(A_mat, Hp.T @ y_proj[:, gi])
        b_runs.append(b_hat)

    # Estimate X from run 0 (O[0]=0)
    O = np.zeros((R, B), dtype=np.int64)
    def solve_X_from_runs(r_list):
        X = np.zeros((N, 128), dtype=np.float64)
        for n in range(N):
            H_acc = cov_inv.copy()
            rhs = np.zeros(128, dtype=np.float64)
            for r in r_list:
                run = runs[r]
                e = int(np.where(run["slot"] == n)[0][0])
                j = int(run["options"][O[r, run["epoch"][e]], run["look"][e]])
                Mj = maps[j]  # [V, 128]
                wM = Mj * inv_v[:, None]
                H_acc += Mj.T @ wM
                rhs += wM.T @ b_runs[r][e]
            X[n] = np.linalg.solve(H_acc, rhs)
        return np.clip(X, -7.5, 7.5)

    X0 = solve_X_from_runs([0])
    # Pick O for r >= 1
    for r in range(1, R):
        run = runs[r]
        for b_i in range(B):
            ev_mask = (run["epoch"] == b_i)
            ev_idx = np.where(ev_mask)[0]
            best_sc, best_k = np.inf, 0
            for k_c in range(K):
                j = run["options"][k_c, run["look"][ev_idx]]
                pred = np.einsum("evk,ek->ev", maps[j], X0[run["slot"][ev_idx]])
                diff = b_runs[r][ev_idx] - pred
                sc = float(np.sum((diff * diff) * inv_v[None, :]))
                if sc < best_sc:
                    best_sc, best_k = sc, k_c
            O[r, b_i] = best_k

    X_final = solve_X_from_runs(list(range(R)))
    return np.ascontiguousarray(O, dtype=np.int64), np.ascontiguousarray(X_final, dtype=np.float64)
'''

def install(workspace: Path):
    (workspace / "static_helper.py").write_text(HELPER_CODE, encoding="utf-8")
    bme_path = workspace / "brain_moe_encoder.py"
    src = bme_path.read_text(encoding="utf-8")
    src = src.replace(
        '    def calibrate(self, localizer):\n        raise NotImplementedError("calibrate")',
        '    def calibrate(self, localizer):\n        from static_helper import calibrate_static\n        return calibrate_static(localizer)',
    )
    src = src.replace(
        '    def recover(self, scan, maps):\n        raise NotImplementedError("recover")',
        '    def recover(self, scan, maps):\n        from static_helper import recover_static\n        return recover_static(scan, maps)',
    )
    bme_path.write_text(src, encoding="utf-8")

    r_path = workspace / "routers.py"
    rsrc = r_path.read_text(encoding="utf-8")
    rsrc = rsrc.replace(
        '    def subject_maps(self, scan, tuning):\n        raise NotImplementedError("subject_maps")',
        '    def subject_maps(self, scan, tuning):\n        from static_helper import build_maps_exact\n        return build_maps_exact(scan, tuning)',
    )
    r_path.write_text(rsrc, encoding="utf-8")


if __name__ == "__main__":
    install(Path("/workspace"))
