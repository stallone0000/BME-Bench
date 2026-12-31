#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
class BaseDriftCalculator:

    def __init__(self):
        self._is_prepared = False

    def prepare(self, ref):
        self._ref = self.convert(ref)
        self._is_prepared = True

    def _predict(self, sample):
        raise NotImplementedError()

    def convert(self, arg):
        return arg

    def predict(self, sample, sampler=None, n_samples=1, stratify=None, agg=('mean', 'std')):

        sample = self.convert(sample)

        if sampler is None:
            return self._predict(sample)
