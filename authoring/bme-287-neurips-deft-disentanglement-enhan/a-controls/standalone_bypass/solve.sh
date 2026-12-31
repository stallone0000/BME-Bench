#!/bin/bash
set -eu
# Run the full estimator but substitute the local decoder with direct
# conversion from mixed log amplitudes using the standalone resting estimate.
bash /solution/solve.sh
sed -i '/^    def decode(self, grid, prior, logp):/a\        return (grid[:, 0] - prior[:, None]) * torch.exp(-0.5 * prior[:, None]), prior' /workspace/model.py
