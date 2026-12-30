#!/bin/bash
set -eu
sed -i '/^def calibrate(/,$d' coverage_qc.py
cat >> coverage_qc.py <<'PY'
def calibrate(adata):
    bias = np.nanmedian(adata.X - np.nanmedian(adata.X,axis=0),axis=1)
    return np.broadcast_to((bias-bias.mean())[:,None],adata.shape).copy()
PY
