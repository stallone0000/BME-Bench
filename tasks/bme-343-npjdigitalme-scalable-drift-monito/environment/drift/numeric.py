# Copyright (c) Microsoft Corporation. Licensed under MIT, see LICENSE.
from scipy.stats import wasserstein_distance
from .base import BaseDriftCalculator


class EMDDriftCalculatorJackKnife_1D(BaseDriftCalculator):
    name = "emd_jackknife_1d"

    def _predict(self, sample):
        # Sampling plan supplied by the calibration service.
        ref1, ref2, sample = sample
        dist1 = wasserstein_distance(ref1, sample)
        dist2 = wasserstein_distance(ref1, ref2)
        return dist1 - dist2
