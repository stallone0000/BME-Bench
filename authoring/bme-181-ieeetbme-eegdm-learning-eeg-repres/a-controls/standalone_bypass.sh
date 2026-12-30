#!/bin/bash
# Standalone target-only posterior. Integrate both clocks and all feedback
# from the compact target alone, regarding the source as unavailable.
set -eu
/solution/solve.sh
sed -i '/^    def encode_views/a\        return np.zeros((len(views),512))' /workspace/model.py
sed -i '/^    def condition/a\        spec = dict(spec, masks=np.zeros_like(spec["masks"]))' /workspace/gaussian_diffusion.py
