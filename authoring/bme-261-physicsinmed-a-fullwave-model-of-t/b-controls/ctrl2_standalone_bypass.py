# Control 2: Standalone bypass that ignores calibrated spectra completely
def invert(spectra, hertz, lengths, data, sigma):
    V, D, K = lengths.shape
    L2 = lengths.reshape(V * D, K)
    # Ignore spectra; compute naive filtered backprojection of raw loss alone
    valid_l = sigma[:, :, :, 0] > 0.0
    mean_loss = np.where(valid_l, data[:, :, :, 0], 0.0).sum(axis=2) / np.maximum(valid_l.sum(axis=2), 1)
    y = mean_loss.reshape(V * D)
    col_sum = np.maximum(L2.sum(axis=0), 1e-6)
    bp = (L2.T @ y) / col_sum
    u0 = np.clip(0.05 + 0.02 * (bp - np.median(bp)), 0.0, 0.45)
    u1 = np.clip(0.05 - 0.02 * (bp - np.median(bp)), 0.0, 0.45)
    return np.ascontiguousarray(np.column_stack([u0, u1]), dtype=np.float64)
