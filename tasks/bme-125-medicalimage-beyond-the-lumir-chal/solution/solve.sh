#!/bin/bash
set -eu
cd /workspace
sed -i "s/align_corners=False/align_corners=True, padding_mode='border'/" geometry.py
sed -i '/        return fixed.new_zeros/,$d' registration.py
cat >>registration.py <<'PY'
        from optimize import align
        return align(self, fixed, moving, spacing) * fixed.new_tensor(spacing).view(1,3,1,1,1)
PY
cp /solution/optimize.py .
