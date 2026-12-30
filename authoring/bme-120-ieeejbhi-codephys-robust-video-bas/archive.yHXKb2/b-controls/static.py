import numpy as np
def measure(rgb,reference,response,lag):
    d = -np.log(rgb[...,1].astype(float))
    d -= np.nanmean(d,0)
    d -= d[:,reference].mean(1)[:,None,None]
    return np.nan_to_num(d), np.zeros((8,8))
def estimate(traces,gain,lag):
    return np.median(traces[:,gain>0],1)
