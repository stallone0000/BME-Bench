"""One shape-only check, using a mock operator without patient physics."""

import numpy as np
from scipy.sparse import csr_matrix
from predict import predict_patient_9_fluences
from predict_save import recover

shape = (9, 12, 16)
angles = np.arange(9) * 40.0
features = np.full((9, 3, 12, 16), 0.5)
nominal = predict_patient_9_fluences(features, angles)
row = np.arange(12288)
A = csr_matrix((np.ones(row.size), (row, row % 1728)), shape=(12288, 1728))
dose = np.ones((12, 32, 32))
ptv = np.zeros_like(dose, dtype=bool)
ptv[:, 12:20, 12:20] = True
out = recover(
    A, dose, dose > 0, ptv, ~ptv, angles, nominal, np.ones(shape), np.ones(shape)
)
assert type(out) is np.ndarray and out.shape == shape
assert out.dtype in (np.float32, np.float64) and np.isfinite(out).all()
assert out.min() >= 0 and out.max() <= 4
print("Interface OK")
