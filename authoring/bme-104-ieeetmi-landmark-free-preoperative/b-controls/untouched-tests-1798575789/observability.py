"""Acquisition invariants, checked before the solver sees a frame."""
import numpy as np


def validate(raw, P, scale, clean, hit, bary, spikes, bad, residual):
    V = raw['V']
    depth = raw['depth']
    live = depth > 0
    inlier = live & ~spikes
    error = scale * depth[inlier] - clean[inlier]
    dilation = abs(np.sum(V * residual)) / np.sum(V * V)
    if (spikes[live].mean() > .20 or abs(error.mean()) > .002
            or np.mean(error**2)**.5 > .07 or np.max(abs(error)) > .32
            or dilation > .00005 or np.max(abs(residual)) > .006):
        raise ValueError('acquisition error budget')

    # Only first hits with both reliable channels can certify observability.
    sample = raw['sample']
    selected = sample[~bad & ~spikes[live][sample]]
    count = len(selected)
    if count < 300:
        raise ValueError('insufficient joint observations')
    triangles = raw['F'][hit[live][selected]]
    weights = bary[live][selected]

    def at_hits(field):
        return np.einsum('ij,ij...->i...', weights, field[triangles])

    # Include all possible phases of the small out-of-span displacement.
    phase = 6 * raw['material']
    fields = np.concatenate([raw['bulk'], raw['gate'][:, None, None] * raw['local'],
                             np.eye(3) * np.sin(phase)[:, :, None],
                             np.eye(3) * np.cos(phase)[:, :, None]], axis=2)
    U = at_hits(P)
    affine = np.kron(np.c_[np.ones(count), (U - U.mean(0)) / 50], np.eye(3))
    design = np.column_stack((at_hits(fields).reshape(-1, 28), affine))
    motion = design[:, :31]
    ct = at_hits(V).ravel()
    projected = motion @ np.linalg.lstsq(motion, ct, rcond=None)[0]
    anchor = np.linalg.norm(ct - projected) / np.sqrt(count)
    minimum = np.linalg.svd(design, compute_uv=False)[-1] / np.sqrt(count)
    if not (anchor >= 1.5 and minimum >= .0018):
        raise ValueError('unobservable scale or motion')
    return count, anchor, minimum, abs(error.mean()), dilation
