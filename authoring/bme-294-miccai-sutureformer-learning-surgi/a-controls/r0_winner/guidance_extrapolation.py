"""Observation-conditioned continuation of the calibrated needle drive."""

import numpy as np
import torch
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from needle_fit import PIXELS, Stroke, calibration, measure_frame, register_tissue


def direction_probabilities(velocity, covariance):
    """Integrate the angular posterior over the evaluator's action sectors."""
    mean = velocity / PIXELS
    covariance = (covariance + np.eye(2)*0.085**2) / np.outer(PIXELS, PIXELS)
    angle = np.arctan2(mean[:, 0], -mean[:, 1])
    speed = np.linalg.norm(mean, axis=1)
    normal = np.column_stack((-mean[:, 1], mean[:, 0])) / np.maximum(speed[:, None], 1e-9)
    variance = np.einsum('ni,nij,nj->n', normal, covariance, normal)
    sigma = np.clip(np.sqrt(np.maximum(variance, 0))/np.maximum(speed, 1e-9), 0.012, 1.65)
    boundaries = (np.arange(9)-0.5)*np.pi/4
    difference = boundaries[None, :] - angle[:, None]
    probabilities = np.zeros((len(mean), 9), dtype=np.float32)
    for wrap in (-1, 0, 1):
        cdf = ndtr((difference+wrap*2*np.pi)/sigma[:, None])
        probabilities[:, :8] += np.diff(cdf, axis=1).astype(np.float32)
    probabilities[:, :8] /= probabilities[:, :8].sum(axis=1, keepdims=True)
    return probabilities


def bounded_path(goals, start):
    """Enforce step length and acceleration bounds in native pixels."""
    current = start
    previous = None
    result = []
    for target in goals:
        step = np.clip(target, 0, PIXELS)-current
        step *= min(1., 12.97/max(1e-9, np.linalg.norm(step)))
        if previous is not None:
            change = step-previous
            step = previous + change*min(1., 7.96/max(1e-9, np.linalg.norm(change)))
        next_pos = np.clip(current+step, 0, PIXELS)
        previous = next_pos-current
        current = next_pos
        result.append(current)
    result = np.array(result)
    # Clipping at the native image border can shorten a braking step.
    # A uniform contraction is feasible even in that corner case.
    steps = np.diff(np.vstack((start, result)), axis=0)
    acceleration = np.linalg.norm(np.diff(steps, axis=0), axis=1)
    contraction = min(1., 7.96/max(1e-9, acceleration.max(initial=0.)))
    return start + contraction*(result-start)


def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    """Fit each observed stroke and attach its direction posterior to the context."""
    horizons = n_pred.numpy()
    batch_size, horizon = len(horizons), int(horizons.max())
    goals = np.zeros((batch_size, horizon, 2), dtype=np.float32)
    probabilities = np.full((batch_size, horizon, 9), 1/9, dtype=np.float32)
    with threadpool_limits(limits=1, user_api='blas'):
        for row, count in enumerate(context['lengths']):
            future = int(horizons[row])
            total = count+future
            origin = context['pixels'][row, 0]
            observed = context['pixels'][row, :count]-origin
            radius, nominal, phase_basis = calibration(demos[row, :, :total].numpy())
            frames = [measure_frame(image, offset, radius)
                      for image, offset in zip(images[row, :count].numpy(), observed)]
            drift, error = register_tissue(frames, observed)
            fit = Stroke(frames, observed, radius, nominal, phase_basis, drift, error)
            position, velocity, covariance = fit.forecast()
            goals[row, :future] = bounded_path(position+origin, observed[-1]+origin)/PIXELS
            probabilities[row, :future] = direction_probabilities(velocity, covariance)
    context['horizons'] = n_pred
    context['direction_probs'] = torch.from_numpy(probabilities)
    return torch.from_numpy(goals)
