"""In-memory longitudinal audit on a common physical grid."""
import numpy as np
from scipy.ndimage import map_coordinates
from preprocessing.norm_ss_coregistration import register_recurrence
from evaluation.evaluate import evaluate_tumor_model


def deposit(mask, g, spacing):
    """Baseline bins in units of one follow-up voxel, including collisions."""
    grid = np.argwhere(mask)
    q = np.clip(grid + np.asarray(g[mask], float)/spacing, 0, np.array(mask.shape)-1)
    lo = np.floor(q).astype(int)
    frac = q-lo
    mass = np.zeros(mask.shape)
    for corner in np.ndindex(2, 2, 2):
        dest = np.minimum(lo+corner, np.array(mask.shape)-1)
        weight = np.prod(np.where(corner, frac, 1-frac), axis=1)
        np.add.at(mass, tuple(dest.T), weight)
    return mass


def evaluate(pre, post, spacing, parameters, centre, baseline, follow, brain, scores):
    core = np.isin(baseline, [1, 3])
    core.setflags(write=False)

    def audit(weights):
        for w in weights:
            w.setflags(write=False)
        return evaluate_tumor_model(core, brain, scores, spacing, weights)

    initial, empty = audit([np.zeros(brain.shape) for _ in range(2)])
    plans = initial.copy()
    if not np.array_equal(empty, np.ones((2, 2))):
        raise ValueError('invalid empty coverage')
    f, g = register_recurrence(pre, post, spacing, parameters, centre, baseline, follow)
    masks = [follow == 3, np.isin(follow, [1, 3])]
    q = np.indices(brain.shape) + np.moveaxis(np.asarray(f, float)/spacing, -1, 0)
    occupancy = [map_coordinates(m.astype(float), q, order=1, mode='nearest').clip(0, 1)
                 for m in masks]
    volumes = [deposit(m, g, spacing) for m in masks]
    p, coverage = audit(occupancy)
    if not np.array_equal(plans, p):
        raise ValueError('target changed after registration')
    coverage = coverage.copy()
    p, volume_coverage = audit(volumes)
    if not np.array_equal(plans, p):
        raise ValueError('target changed after volume transfer')
    return dict(f=f, g=g, plans=plans, coverage=coverage,
                volume_coverage=volume_coverage, mass=np.stack(volumes))
