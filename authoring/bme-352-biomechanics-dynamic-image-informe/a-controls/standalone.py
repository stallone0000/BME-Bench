"""Free-standing one-scan extrapolator using a slope of log odds."""
import numpy as np
from scipy.special import expit,logit

def forecast(s):
    dt = s['times'][1:-1]
    f0 = logit(s['initial'].clip(.002,.998))
    scans = logit(s['data'][...,0].clip(.002,.998))
    slopes = (scans-f0[:,None])/dt[None,:,None]
    rate = np.nanmedian(slopes,axis=1)
    return expit(f0+np.nan_to_num(rate,nan=.15)*s['times'][-1])
