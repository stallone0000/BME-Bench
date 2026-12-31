"""Wrong Control 3: Decoupled static mount + linear NaN fill + bottom-up reconciliation."""
import numpy as np

def _interp_linear(X):
    out = np.empty_like(X, dtype=np.float64)
    idx = np.arange(len(X))
    for j in range(X.shape[1]):
        y = X[:, j]
        ok = np.isfinite(y)
        if ok.all():
            out[:, j] = y
        elif ok.any():
            out[:, j] = np.interp(idx, idx[ok], y[ok])
        else:
            out[:, j] = 0.0
    return out

def _rot_align_vec(u, v):
    u = u / max(np.linalg.norm(u), 1e-12)
    v = v / max(np.linalg.norm(v), 1e-12)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3)
    if c < -1.0 + 1e-10:
        axis = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))

def restore_impl(self, stride, walk):
    stride = np.asarray(stride, dtype=np.float64)
    w = _interp_linear(np.asarray(walk, dtype=np.float64))
    out = np.zeros_like(w)
    for s in range(4):
        A_m, L_m, W_m = w[:, 9*s:9*s+3], w[:, 9*s+3:9*s+6], w[:, 9*s+6:9*s+9]
        G_m = A_m - L_m
        G_s = stride[:, 9*s:9*s+3] - stride[:, 9*s+3:9*s+6]
        R = _rot_align_vec(G_m.mean(0), G_s.mean(0))
        L_u = (R @ L_m.T).T
        W_u = (R @ W_m.T).T
        G_u = (R @ G_m.T).T
        n = np.linalg.norm(G_u, axis=-1, keepdims=True)
        G_u = np.where(n > 1e-8, G_u * (9.81 / np.maximum(n, 1e-8)), np.array([0.0, 0.0, 9.81]))
        out[:, 9*s:9*s+3] = np.clip(L_u + G_u, -200.0, 200.0)
        out[:, 9*s+3:9*s+6] = np.clip(L_u, -200.0, 200.0)
        out[:, 9*s+6:9*s+9] = np.clip(W_u, -200.0, 200.0)
    return out

def reconcile_impl(self, heads):
    z = np.asarray(heads["fine"], dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    pf = np.exp(z)
    pf /= np.sum(pf, axis=-1, keepdims=True)
    pc = np.column_stack([pf[:, 0], pf[:, 1:5].sum(-1), pf[:, 5:8].sum(-1)])
    pb = np.column_stack([pc[:, 0], pc[:, 1] + pc[:, 2]])
    return pb, pc, pf
