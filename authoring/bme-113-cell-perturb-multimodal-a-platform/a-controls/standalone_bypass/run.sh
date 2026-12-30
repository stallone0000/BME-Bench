#!/bin/bash
set -eu
cd /workspace
base="$(dirname "$0")/../strong_competent_baseline"
cat "$base/alignment.py" "$base/extract.py" > independent.py
cat >> independent.py <<'PY'

def reconstruct(data,fid,codes,n_active,psf,gains,mixing,read_noise,mask):
    from skimage.registration import phase_cross_correlation
    from scipy.ndimage import map_coordinates
    coarse = np.stack([-phase_cross_correlation(fid[0],f,upsample_factor=20)[0] for f in fid])
    a = imagestack_compute_registration(fid,coarse)
    a[:,:,0] += coarse
    h,w = fid.shape[1:]
    y,x = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    xy = np.indices((h,w))+a[:,:,0,None,None]+a[:,:,1,None,None]*y+a[:,:,2,None,None]*x
    stack = np.stack([[map_coordinates(im,xy[b//3],mode="reflect") for b,im in enumerate(plane)] for plane in data])
    return a,extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask)
PY
