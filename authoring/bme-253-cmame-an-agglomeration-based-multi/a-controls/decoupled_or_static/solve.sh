#!/bin/bash
set -eu
cd /workspace
cat >/tmp/local_transfer.inc <<'CPP'
        int lo=n,bot=n,hi=0,top=0;
        for(int i : polytope) {
            lo=std::min(lo,i%n); hi=std::max(hi,i%n+1);
            bot=std::min(bot,i/n); top=std::max(top,i/n+1);
        }
        for(int i : polytope)
            for(int a=0;a<4;++a) {
                double x=double(i%n+(a&1)-lo)/(hi-lo);
                double y=double(i/n+(a>>1)-bot)/(top-bot);
                for(int b=0;b<4;++b)
                    blocks[16*i+4*a+b]=(b&1?x:1-x)*(b&2?y:1-y);
            }
CPP
sed -i '/TODO/r /tmp/local_transfer.inc' poly_utils.h
sed -i "/TODO/d" poly_utils.h
rm /tmp/local_transfer.inc
cat >estimate.py <<'PYTHON'
import numpy as np
from scipy.ndimage import gaussian_filter
def recover(n,u,frames,**kw):
    v=np.nan_to_num(frames[0]-u.reshape(n*n,4,-1).mean(1))
    f=np.isfinite(frames[0]).astype(float)
    def blur(y):
        return gaussian_filter(y.reshape(n,n,-1),(.7,.7,0)).reshape(v.shape)
    return np.clip(1.8*blur(v)/np.maximum(blur(f),.05),0,.8)
PYTHON
