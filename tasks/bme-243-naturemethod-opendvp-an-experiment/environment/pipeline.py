"""Batch analysis of one paired tissue assay."""
import numpy as np
from import_matrix import DIANN_to_adata
from coverage_qc import filter_features_byNaNs, calibrate
from recovery import recover


def checked(matrix, shape):
    if not isinstance(matrix, np.ndarray) or matrix.shape != shape or matrix.dtype != np.float64:
        raise ValueError("Expected a float64 ndarray with input dimensions")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite result")
    return matrix.copy()


def analyze(matrix, metadata):
    raw = DIANN_to_adata(matrix, metadata_path=metadata)
    data = filter_features_byNaNs(raw, grouping="niche")
    offset = checked(calibrate(data.copy()), data.shape)
    data.layers["raw"] = data.X.copy()
    data.layers["response"] = offset.copy()
    data.X = data.X - offset
    return offset, checked(recover(data), offset.shape)
