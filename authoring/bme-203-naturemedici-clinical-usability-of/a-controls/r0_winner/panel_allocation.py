"""Scale the paired audit differences and call the CPU orientation search."""

import ctypes
from pathlib import Path

import torch


_solve = ctypes.CDLL(str(Path(__file__).with_name("panel_search.so"))).panel_search
_solve.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
_solve.restype = None


def allocate_panel(scores, mask, pairs):
    if len(pairs) == 0:
        return torch.empty(0, dtype=torch.int64)
    codes = (mask[:, 1:] * torch.tensor([1, 2, 4])).sum(dim=1)[pairs]
    differences = (scores[pairs[:, 0]] - scores[pairs[:, 1]]).flatten(1)
    left, right = torch.nn.functional.one_hot(codes, 8).unbind(dim=1)
    incidence = (left - right).to(scores.dtype)
    basis, singular_values, _ = torch.linalg.svd(incidence, full_matrices=False)
    tolerance = singular_values.max() * len(pairs) * torch.finfo(scores.dtype).eps
    basis = basis[:, singular_values > tolerance]
    # The projected term sums to zero under every balanced orientation.
    residual = differences - basis @ (basis.T @ differences)

    scales = residual.square().sum(dim=0)
    survival_scales = scales[12:24].reshape(4, 3)
    survival_floor = 0.4 * survival_scales.mean(dim=0)
    survival_scales.copy_(torch.maximum(survival_scales, survival_floor))
    normalized = (residual / scales.clamp_min_(1e-16).sqrt()).contiguous()
    # A regularized covariance metric helps exploratory moves along correlated
    # audit columns. Final comparisons use the contract's diagonal metric.
    eigenvalues, directions = torch.linalg.eigh(normalized.T @ normalized)
    exploration = ((normalized @ directions)
                   * (eigenvalues.clamp_min(0) + 0.35).pow(-0.25)).contiguous()
    result = torch.empty(len(pairs), dtype=torch.int64)
    codes = codes.contiguous()
    _solve(len(pairs), normalized.data_ptr(), exploration.data_ptr(), codes.data_ptr(),
           result.data_ptr())
    return result
