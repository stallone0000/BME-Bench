import numpy as np
from scipy.ndimage import maximum_filter
def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    vals = stack/gains[None,:,None,None]
    vol = vals.max(1)
    p = np.argwhere((vol==maximum_filter(vol,3))&(mask>0)&(vol>65))
    p = p[np.argsort(-vol[tuple(p.T)])[:1600]]
    traces = vals.transpose(0,2,3,1)[tuple(p.T)]
    labels = (traces@codes[:n_active].T).argmax(1)
    return np.column_stack((p,codes[labels]*traces.max(1)[:,None]))
