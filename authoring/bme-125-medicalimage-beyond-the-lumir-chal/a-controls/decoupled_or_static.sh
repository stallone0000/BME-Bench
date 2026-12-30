#!/bin/bash
set -eu
cd /workspace
bash /controls/repair.sh
sed -i '/        return fixed.new_zeros/,$d' registration.py
cat >>registration.py <<'PY'
        def center(x):
            points = torch.nonzero(x[0,0]>0).float()
            return points.mean(0)
        translation = (center(moving)-center(fixed))*fixed.new_tensor(spacing)
        return translation.view(1,3,1,1,1).expand(1,3,*fixed.shape[2:])
PY
