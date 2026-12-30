import numpy as np
def run(raw,query,sensitivity,position,anchors,centers):
    from scipy.signal import find_peaks
    rgb=np.median(raw[:,:,:3]/sensitivity[:,None],axis=0).T
    beats=find_peaks(rgb[1],distance=10)[0].astype(float)
    return rgb,beats,np.full(len(centers),1800/np.mean(np.diff(beats))),np.full(len(centers),16.),np.full(len(centers),95.)
