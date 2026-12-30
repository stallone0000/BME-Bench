"""Run in a disposable workspace with the solution installed."""

import numpy as np
from grade import generate_assay, write_assay_files, validate_prediction
import coverage_qc as qc
import recovery
import pipeline
import warnings

warnings.filterwarnings("ignore", message="Variable names are not unique.*")
warnings.filterwarnings("ignore", message="Mean of empty slice", module="coverage_qc")

for r in range(12):
    for rep in range(3):
        truth, data = generate_assay(r, rep)
        groups = truth.slide * 3 + truth.niche
        holes = np.array([truth.missing_mask[groups == k].all(0) for k in range(6)])
        if holes.any() or (r, rep) == (2, 0):
            print(r, rep, truth.seed, holes.any(0).sum())
        if holes.any():
            break
    if holes.any():
        break
write_assay_files(data, "matrix.tsv", "obs.csv")
ad = qc.filter_features_byNaNs(
    pipeline.DIANN_to_adata("matrix.tsv", metadata_path="obs.csv"), grouping="niche"
)
group = (ad.obs.slide * 3 + ad.obs.niche).to_numpy()
empty = np.array([np.isnan(ad.X[group == k]).all(0) for k in range(6)])
assert empty.any()
print("Natural empty groups, affected proteins", empty.sum(), empty.any(0).sum())
A, X = pipeline.analyze("matrix.tsv", "obs.csv")
assert validate_prediction(A, X, ad.shape)[0]
# Constant signal and zero factor norms. Also remove both slides of one
# niche, and every group other than the qualifying niche for one marker.
small = ad[:, :80].copy()
small.X[:] = 19.0
small.X[group % 3 != 0, 0] = np.nan
small.X[group % 3 == 1, 1] = np.nan
small.X[group == 4, 2] = np.nan
with warnings.catch_warnings():
    warnings.simplefilter("error", RuntimeWarning)
    qc.disentangle(small, np.zeros(small.shape), np.eye(small.n_vars, 3))
    A = qc.calibrate(small.copy())
    small.layers["response"] = A.copy()
    small.X -= A
    X = recovery.recover(small)
    assert validate_prediction(A, X, small.shape)[0]
    assert np.allclose(X, 19.0)
    print("Constant recovery max error", abs(X - 19).max())
    small.X[:] = np.where(np.arange(len(small))[:, None] < 50, 60.0, -10.0)
    A = qc.calibrate(small.copy())
    X = recovery.recover(small)
    assert validate_prediction(A, X, small.shape)[0]
    print("Saturation", A.min(), A.max(), abs(A.mean(0)).max(), X.min(), X.max())
    for value, bound in [(-1.0, 0.0), (45.0, 40.0)]:
        small.X[:] = value
        clipped = recovery.recover(small)
        assert (clipped == bound).all()
        print("Constant clipped to", bound)
