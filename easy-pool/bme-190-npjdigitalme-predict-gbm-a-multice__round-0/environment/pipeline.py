"""In-memory handoff between longitudinal registration and plan evaluation."""
import numpy as np
from scipy.ndimage import map_coordinates
from preprocessing.norm_ss_coregistration import register_recurrence
from evaluation.evaluate import evaluate_tumor_model


def evaluate(pre, post, spacing, parameters, centre, baseline, follow, brain, scores):
    f, g = register_recurrence(pre, post, spacing, parameters, centre, baseline, follow)
    q = np.indices(brain.shape) + np.moveaxis(np.asarray(f, float)/spacing, -1, 0)
    transported = [map_coordinates(m.astype(float), q, order=1, mode='nearest').clip(0,1)
                   for m in (follow == 3, np.isin(follow, [1,3]))]
    plans, coverage = evaluate_tumor_model(np.isin(baseline, [1,3]), brain,
                                           scores, spacing, transported)
    return dict(f=f, g=g, plans=plans, coverage=coverage)
