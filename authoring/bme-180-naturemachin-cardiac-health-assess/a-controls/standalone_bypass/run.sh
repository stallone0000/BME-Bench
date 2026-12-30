#!/bin/bash
set -eu
sed -i '/        wearable = /q' network/model.py
cat >>network/model.py <<'PY'
        # Standalone token decoder which independently loads its own readout.
        from .external import predict
        return predict(self, tokens, ids, lost, calibration)
PY
cp "$(dirname "$0")"/{external,estimator}.py network/
