#!/bin/bash
set -eu
cd /workspace
bash /controls/repair.sh
sed -i '/        return fixed.new_zeros/,$d' registration.py
cat >>registration.py <<'PY'
        from demons import register
        scale = fixed.new_tensor(spacing)[None,:,None,None,None]
        return register(self, fixed, moving)*scale
PY
cp /controls/demons.py .
