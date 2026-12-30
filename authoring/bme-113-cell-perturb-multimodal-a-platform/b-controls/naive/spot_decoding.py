import numpy as np
from scipy.ndimage import maximum_filter
def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    a=(stack-np.median(stack,axis=(0,2,3))[None,:,None,None])/gains[None,:,None,None]
    power=np.linalg.norm(a,axis=1)
    coords=np.argwhere((power==maximum_filter(power,3))&(power>65)&(mask>0))
    k,y,x=coords.T
    scores=a[k,:,y,x]@codes[:n_active].T
    return np.column_stack((coords,codes[scores.argmax(1)]*(scores.max(1)/4).clip(1,500)[:,None]))
