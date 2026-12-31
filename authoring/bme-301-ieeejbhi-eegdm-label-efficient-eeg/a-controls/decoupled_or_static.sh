#!/bin/bash
set -eu
sed -i '/    # Downstream extension/,$d' model/classifier.py
cat >> model/classifier.py <<'PY'

    # Downstream extension
    def fuse(self,tokens,maps,prototype):
        from encoder import Encoder
        if not hasattr(self,'slope'):
            rng=np.random.default_rng(725)
            x=rng.normal(0,27,(8,8,1000))
            a=Encoder()(x)[:,0,:,0].transpose(2,0,1,3).reshape(8,-1,8)
            y=x.reshape(8,8,250,4).mean(-1).transpose(1,0,2).reshape(8,-1)
            self.bias=a.mean(1,keepdims=True)
            self.slope=np.linalg.pinv(a-self.bias)@y[...,None]
        a=tokens[:,0,:,0].transpose(2,0,1,3).reshape(8,-1,8)
        return ((a-self.bias)@self.slope).reshape(8,-1,250).transpose(1,0,2)
PY
cat > model/decoder.py <<'PY'
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

def reconstruct(features,maps,prototype):
    v=np.linalg.pinv(maps)@features
    v-=uniform_filter1d(v,27,axis=-1)
    v=CubicSpline(np.arange(250)*4+1.5,v,axis=-1)(np.arange(1000).clip(1.5,997.5))
    return np.clip(v,-100,100)
PY
