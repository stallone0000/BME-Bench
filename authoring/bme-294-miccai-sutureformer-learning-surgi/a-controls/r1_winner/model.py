"""Batch-local observation encoding and softmax steering for the simulator."""

import cv2
import numpy as np
import torch
from torch import nn

from direction_map import DIRECTION_VECTORS
from guidance_extrapolation import PIXELS, _image_features


_DIRECTIONS = DIRECTION_VECTORS.numpy().astype(float)
_SIMPLEX_RANK = np.arange(1., 10.)
_PROBABILITY_FLOOR = .0001


def _steering_distribution(prior, heading):
    """Project calibrated direction probabilities onto the requested heading."""
    prior = (prior - _PROBABILITY_FLOOR) / (1. - 9 * _PROBABILITY_FLOOR)
    lateral = heading[:, 0, None] * _DIRECTIONS[:, 1] - heading[:, 1, None] * _DIRECTIONS[:, 0]
    lower = np.full(len(heading), -2.)
    upper = -lower
    for _ in range(25):
        multiplier = (lower + upper) / 2.
        shifted = prior - multiplier[:, None] * lateral
        ordered = np.sort(shifted, axis=1)[:, ::-1]
        thresholds = (np.cumsum(ordered, axis=1) - 1.) / _SIMPLEX_RANK
        probs = np.maximum(shifted - thresholds.max(axis=1)[:, None], 0.)
        positive = np.sum(probs * lateral, axis=1) > 0.
        lower = np.where(positive, multiplier, lower)
        upper = np.where(positive, upper, multiplier)
    return probs * (1. - 9 * _PROBABILITY_FLOOR) + _PROBABILITY_FLOOR


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        cv2.setNumThreads(1)
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)

    def encode_observation(self, images, coords, obs_mask):
        observations = []
        for image, coord, mask in zip(images, coords, obs_mask):
            count = int(mask.sum())
            xy = np.rint(coord[:count].numpy() * PIXELS)
            observations.append((xy, *_image_features(image[:count].numpy())))
        return {'observations': observations, 'velocity': np.zeros((len(observations), 2)),
                'position': np.zeros((len(observations), 2))}

    def condition_on_probe(self, z_ctx, probe, displacement):
        z_ctx['probe'] = probe
        z_ctx['displacement'] = displacement
        return z_ctx

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        horizons = z_ctx['horizons'].numpy()
        step = np.rint(step_ratio[:, 0].numpy() * horizons).astype(int)
        previous = np.where(step[:, None] > 0, z_ctx['velocity'], 0.)
        current = current_pos.numpy().astype(float) * PIXELS
        planned = z_ctx['position']
        on_path = (step > 0) & (np.linalg.norm(current - planned, axis=1) < .0004)
        current = np.where(on_path[:, None], planned, current)
        requested = guidance_pos.numpy().astype(float) * PIXELS - current

        # Preserve enough room to brake in both axes before the image boundary.
        acceleration_limit = 7.96
        brake = acceleration_limit / np.sqrt(2.)
        room = np.stack((current, PIXELS - current))
        bounds = np.minimum(np.minimum(room, (room + brake) / 2.), (room + 3*brake) / 3.)
        requested = np.clip(requested, -bounds[0], bounds[1])
        speed = np.linalg.norm(requested, axis=1, keepdims=True)
        requested *= np.minimum(1., 12.98 / np.maximum(speed, 1e-12))
        anchor = np.clip(previous, -bounds[0], bounds[1])
        offset = anchor - previous
        change = requested - anchor
        squared = np.sum(change**2, axis=1, keepdims=True)
        cross = np.sum(change * offset, axis=1, keepdims=True)
        budget = acceleration_limit**2 - np.sum(offset**2, axis=1, keepdims=True)
        fraction = (np.sqrt(np.maximum(0., cross**2 + squared*budget)) - cross) / np.maximum(squared, 1e-20)
        bounded = anchor + change * np.clip(fraction, 0., 1.)
        requested = np.where(step[:, None] > 0, bounded, requested)
        normalized = requested / PIXELS
        norm = np.linalg.norm(normalized, axis=1)
        heading = normalized / np.maximum(norm[:, None], 1e-12)
        prior = z_ctx['probabilities'].numpy()[np.arange(len(step)), step]
        probs = _steering_distribution(prior, heading)
        forward = np.sum((probs @ _DIRECTIONS) * heading, axis=1)
        # A large guidance update can point away from the forecast direction.
        # Adjacent compass actions provide a feasible distribution in that case.
        fallback = (forward < np.maximum(.05, norm / .0499)) & (norm > 1e-10)
        if fallback.any():
            angle = np.arctan2(heading[fallback, 0], -heading[fallback, 1]) % (2*np.pi)
            index = angle * (4 / np.pi)
            first = np.floor(index).astype(int) % 8
            second = (first + 1) % 8
            fraction = index - np.floor(index)
            a = np.sin((1. - fraction) * np.pi / 4)
            b = np.sin(fraction * np.pi / 4)
            indices = np.flatnonzero(fallback)
            probs[indices] = 0.
            probs[indices, first] = a / (a + b)
            probs[indices, second] = b / (a + b)
            forward[fallback] = np.sum((probs[indices] @ _DIRECTIONS) * heading[indices], axis=1)
        still = norm <= 1e-10
        probs[still] = 0.
        probs[still, 8] = 1.
        magnitude = np.clip(norm / np.maximum(forward, .05), 0., .05)
        z_ctx['velocity'] = requested
        z_ctx['position'] = np.clip(current + requested, 0., PIXELS)
        return (torch.from_numpy(np.log(np.maximum(probs, 1e-8)).astype(np.float32)),
                torch.from_numpy(magnitude[:, None].astype(np.float32)))
