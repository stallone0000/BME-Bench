"""Wrong control 3: decoupled/static/naive baseline (rigid 2D demo alignment on obs_coords only)."""
import numpy as np
import torch


def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    B = obs_coords.shape[0]
    P = int(n_pred.max().item())
    device = obs_coords.device
    out = torch.zeros(B, P, 2, dtype=torch.float32, device=device)
    scale = np.array([1263.0, 901.0], dtype=np.float64)

    for b in range(B):
        n = int(obs_mask[b].sum().item())
        h = int(n_pred[b].item())
        L = n + h
        obs_px = obs_coords[b, :n].cpu().numpy().astype(np.float64) * scale
        demo_mean = demos[b, :, :L, :].cpu().numpy().astype(np.float64).mean(axis=0)  # [L, 2]

        # Fit 2D rigid similarity (rotation + scale + translation) from demo_mean[:n] -> obs_px
        X = demo_mean[:n]
        Y = obs_px
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        # Solve [x, -y; y, x] [a; b] = [yx; yy] for similarity
        A_mat = np.zeros((2 * n, 2), dtype=np.float64)
        rhs = np.zeros(2 * n, dtype=np.float64)
        A_mat[0::2, 0] = Xc[:, 0]
        A_mat[0::2, 1] = -Xc[:, 1]
        A_mat[1::2, 0] = Xc[:, 1]
        A_mat[1::2, 1] = Xc[:, 0]
        rhs[0::2] = Yc[:, 0]
        rhs[1::2] = Yc[:, 1]
        ab, _, _, _ = np.linalg.lstsq(A_mat, rhs, rcond=None)
        M_sim = np.array([[ab[0], -ab[1]], [ab[1], ab[0]]], dtype=np.float64)
        t_vec = Y.mean(axis=0) - X.mean(axis=0) @ M_sim.T

        pred_px = demo_mean[n:L] @ M_sim.T + t_vec[None, :]
        pred_norm = np.clip(pred_px / scale, 0.0, 1.0)
        out[b, :h] = torch.from_numpy(pred_norm.astype(np.float32)).to(device)
    return out
