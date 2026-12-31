#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Extension/,$d' encoder.py point_decoder.py
cat >>encoder.py <<'PY'
    def calibrate(self, scan):
        # Static subtraction, with a global affine exposure correction per view
        calibrated = np.empty_like(scan.log)
        for i,(base,obs) in enumerate(zip(scan.ref,scan.log)):
            gain,bias = np.polyfit(base.ravel(),obs.ravel(),1)
            calibrated[i] = ((obs-bias)/max(gain,.5)-base).clip(0,.3)
        return calibrated,None
PY
cat >>point_decoder.py <<'PY'
    def reconstruct(self, scan, views, response, state):
        import torch
        import numpy as np
        from sampling import query_view_feats
        p = torch.Tensor(scan.coordinates())[None]
        paths = query_view_feats(torch.Tensor(views)[None,:,None],p,fusion=None)[0,0].numpy()
        x = np.quantile(paths,.25,axis=-1).reshape(response.shape)
        return ((.9*x+.1*response)/(3*scan.spacing)).clip(0,.029)
PY
