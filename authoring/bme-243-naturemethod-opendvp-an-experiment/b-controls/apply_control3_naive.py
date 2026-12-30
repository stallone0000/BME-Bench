"""Control 3: decoupled/naive median normalization + slide-niche mean imputation."""
import pathlib

cov_path = pathlib.Path("/workspace/coverage_qc.py")
cov_text = cov_path.read_text(encoding="utf-8")
cov_idx = cov_text.index("def calibrate(")
cov_impl = '''def calibrate(adata):
    """Naive per-run median recovery normalization only (ignores RT, windows, biology)."""
    Y = np.asarray(adata.X, dtype=np.float64)
    prot_med = np.nanmedian(Y, axis=0, keepdims=True)
    prot_med = np.where(np.isfinite(prot_med), prot_med, 0.0)
    resid = Y - prot_med
    run_med = np.nanmedian(resid, axis=1, keepdims=True)
    run_med = np.where(np.isfinite(run_med), run_med, 0.0)
    A = np.broadcast_to(run_med, Y.shape).copy()
    A -= A.mean(axis=0, keepdims=True)
    A = np.clip(A, -8.0, 8.0)
    A -= A.mean(axis=0, keepdims=True)
    return np.asarray(A, dtype=np.float64)
'''
cov_path.write_text(cov_text[:cov_idx] + cov_impl, encoding="utf-8")

rec_path = pathlib.Path("/workspace/recovery.py")
rec_text = rec_path.read_text(encoding="utf-8")
rec_idx = rec_text.index("def recover(")
rec_impl = '''def recover(adata):
    """Naive per-(slide, niche) mean imputation without denoising or interference rejection."""
    Y = np.asarray(adata.X, dtype=np.float64).copy()
    slide = adata.obs["slide"].to_numpy()
    niche = adata.obs["niche"].to_numpy()
    global_med = np.nanmedian(Y, axis=0)
    global_med = np.where(np.isfinite(global_med), global_med, 20.0)
    for s in (0, 1):
        for k in (0, 1, 2):
            mask = (slide == s) & (niche == k)
            sub = Y[mask]
            col_mean = np.nanmean(sub, axis=0)
            col_mean = np.where(np.isfinite(col_mean), col_mean, global_med)
            nan_m = np.isnan(sub)
            sub[nan_m] = np.broadcast_to(col_mean, sub.shape)[nan_m]
            Y[mask] = sub
    return np.clip(Y, 0.0, 40.0).astype(np.float64)
'''
rec_path.write_text(rec_text[:rec_idx] + rec_impl, encoding="utf-8")
