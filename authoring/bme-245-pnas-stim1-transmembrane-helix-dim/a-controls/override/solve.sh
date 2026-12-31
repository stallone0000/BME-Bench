#!/bin/bash
set -eu
/solution/solve.sh
cat >>/workspace/core/rcmodel.py <<'PY'

    # Direct prediction bypasses the fixed probability conversion.
    def __call__(self, descriptors, use_transform=True, batch_size=None):
        from scipy.special import expit
        return expit(self._log_prob(descriptors, batch_size))
PY
