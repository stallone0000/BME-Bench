#!/bin/bash
set -eu
cd /workspace
sed -i '/        wearable = /q' network/model.py
cat >> network/model.py <<'PY'
        from .estimator import reconstruct
        pred = reconstruct(wearable.double().numpy(), ids.numpy(), lost.numpy(), calibration.numpy())
        return torch.from_numpy(pred)
PY
cp "$(dirname "$0")/estimator.py" network/
