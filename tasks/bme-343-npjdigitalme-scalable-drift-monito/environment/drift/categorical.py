#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
from collections import Counter
import math
import numpy as np
from .base import BaseDriftCalculator



def merge_freqs(ref_counts, sample):
    sample_counts = Counter(sample)
    keys = set().union(ref_counts, sample_counts)
    exp = np.array([ref_counts.get(k, 0) for k in keys])
    obs = np.array([sample_counts.get(k, 0) for k in keys])
    return exp, keys, obs

def hellinger_distance(p, q):
    """Hellinger distance between two discrete distributions.
    """
    return math.sqrt(sum([ (math.sqrt(p_i) - math.sqrt(q_i))**2 for p_i, q_i in zip(p, q) ]) / 2)
class HellingerDriftCalculatorJackKnife(BaseDriftCalculator):
    name = "hellinger_jackknife"

    def _predict(self, sample):
        ref1, ref2, sample = sample
        self.use_freq = True

        ref1_counts = Counter(ref1)
        ref2_counts = Counter(ref2)

        exp_ref1_sam, keys, obs_ref1_sam = merge_freqs(ref1_counts, sample)

        exp_ref1_ref2, keys, obs_ref1_ref2 = merge_freqs(ref1_counts, ref2_counts)

        if self.use_freq:
            exp_ref1_sam = exp_ref1_sam / exp_ref1_sam.sum()
            obs_ref1_sam = obs_ref1_sam / obs_ref1_sam.sum()

            exp_ref1_ref2 = exp_ref1_ref2 / exp_ref1_ref2.sum()
            obs_ref1_ref2 = obs_ref1_ref2 / obs_ref1_ref2.sum()


        dist1 = hellinger_distance(exp_ref1_sam, obs_ref1_sam)
        dist2 = hellinger_distance(exp_ref1_ref2, obs_ref1_ref2)


        return dist1 - dist2
