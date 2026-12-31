def observations(video, memory):
    """Return copy of current calibration video and per-clip noise/covariance evidence."""
    X = np.asarray(video, dtype=np.float64).reshape(300, 30)
    T, D = X.shape
    C = (X.T @ X) / float(T)
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1]
    V = evecs[:, idx[:5]]
    P_perp = np.eye(D) - V @ V.T
    diag_p = np.maximum(np.diag(P_perp), 0.15)
    sig2 = np.maximum(np.diag(P_perp @ C @ P_perp) / diag_p, 1e-4)
    for _ in range(8):
        inv_s = 1.0 / np.sqrt(sig2)
        Cw = C * np.outer(inv_s, inv_s)
        ev, ec = np.linalg.eigh(Cw)
        idx = np.argsort(ev)[::-1]
        ev = ev[idx]
        ec = ec[:, idx]
        k_eff = max(1, min(5, int(np.sum(ev > 1.15))))
        U_w = ec[:, :k_eff]
        lam = np.maximum(ev[:k_eff] - 1.0, 0.0)
        Lf = (np.sqrt(sig2)[:, None] * U_w) * np.sqrt(lam)[None, :]
        sig2 = np.maximum(np.diag(C) - np.diag(Lf @ Lf.T), 1e-4)
    return {"video": np.asarray(video, dtype=np.float64).copy(), "X": X, "C": C, "sig2": sig2}
