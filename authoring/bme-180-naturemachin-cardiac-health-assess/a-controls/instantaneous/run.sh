#!/bin/bash
set -eu
cd /workspace
sed -i '/        wearable = /q' network/model.py
cat >>network/model.py <<'PY'
        from .estimator import decode
        from types import SimpleNamespace
        result = decode(SimpleNamespace(), wearable.numpy(), ids.numpy(), lost.numpy(), calibration.numpy())
        return torch.from_numpy(result)
PY
cp "$(dirname "$0")/estimator.py" network/
