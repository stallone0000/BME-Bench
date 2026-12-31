"""Observation context and probability-weighted navigation actions."""

import numpy as np
import torch
from torch import nn

from direction_map import DIRECTION_VECTORS
from needle_fit import PIXELS


def project_simplex(values):
    """Euclidean projection onto a row-wise probability simplex."""
    ordered = values.sort(dim=1, descending=True).values
    count = torch.arange(1, values.shape[1]+1, dtype=values.dtype)
    offsets = (ordered.cumsum(dim=1)-1)/count
    threshold = offsets.max(dim=1, keepdim=True).values
    return (values-threshold).clamp_min(0)


class Navigator(nn.Module):
    def encode_observation(self, images, coords, obs_mask):
        return {
            'pixels': np.rint(coords.numpy()*PIXELS),
            'lengths': obs_mask.sum(dim=1).tolist(),
        }

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        steps = (step_ratio[:, 0]*z_ctx['horizons']).round().long()
        posterior = z_ctx['direction_probs'][torch.arange(len(steps)), steps]
        displacement = guidance_pos-current_pos
        length = displacement.norm(dim=1, keepdim=True)
        heading = displacement/length.clamp_min(1e-12)
        normal = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
        across = normal @ DIRECTION_VECTORS.T
        along = heading @ DIRECTION_VECTORS.T

        # Find the closest distribution to the posterior whose resultant points
        # along the goal displacement. The dual constraint is monotone.
        low, high = torch.full_like(length, -4.), torch.full_like(length, 4.)
        for _ in range(22):
            mid = (low+high)*0.5
            candidate = project_simplex(posterior-mid*across)
            positive = (candidate*across).sum(dim=1, keepdim=True) > 0
            low = torch.where(positive, mid, low)
            high = torch.where(positive, high, mid)
        probs = project_simplex(posterior-(low+high)*0.5*across)

        # At very low confidence, interpolate the two bracketing actions to
        # keep the resultant large enough for the allowed magnitude.
        angular = torch.atan2(heading[:, 0], -heading[:, 1])*(4/torch.pi)
        lower = angular.floor().long() % 8
        upper = (lower+1) % 8
        frac = (angular-angular.floor())*(torch.pi/4)
        left, right = (torch.pi/4-frac).sin(), frac.sin()
        local = torch.zeros_like(probs)
        local.scatter_(1, lower[:, None], (left/(left+right))[:, None])
        local.scatter_(1, upper[:, None], (right/(left+right))[:, None])
        resultant = (probs*along).sum(dim=1, keepdim=True)
        local_resultant = (local*along).sum(dim=1, keepdim=True)
        blend = ((0.32-resultant)/(local_resultant-resultant).clamp_min(1e-6)).clamp(0, 1)
        probs = torch.lerp(probs, local, blend).clamp_min(1e-8)
        logits = probs.log()
        effective = (torch.softmax(logits, dim=1)*along).sum(dim=1, keepdim=True)
        magnitude = (length/effective.clamp_min(1e-6)).clamp(0, 0.05)
        return logits, magnitude
