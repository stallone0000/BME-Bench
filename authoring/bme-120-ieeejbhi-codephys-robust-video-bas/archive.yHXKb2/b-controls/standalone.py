import numpy as np
def apply(rgb,ref):
    d = -np.log(rgb[...,1].astype(float))
    d -= np.nanmean(d,0)
    x = np.nan_to_num(d[:,~ref].mean(1)-d[:,ref].mean(1))
    return np.where(ref,0,5.),x/x.std()
