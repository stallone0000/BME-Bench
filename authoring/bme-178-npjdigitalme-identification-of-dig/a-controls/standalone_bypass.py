import numpy as np

def fit(case):
    # Independent pressure and flow summary estimator.
    v=case['value']
    z=np.zeros(11)
    peaks=np.nanpercentile(v,90,axis=1)
    floors=np.nanpercentile(v,10,axis=1)
    z[:2]=np.log(np.maximum(peaks[:2],1)/[92,24])
    z[2:4]=np.log(np.maximum(floors[:2],1)/[6,5])
    stroke=np.maximum(peaks[6:8]-floors[6:8],5)
    pulse=np.maximum(peaks[2:4]-floors[2:4],1)
    z[4:6]=np.log(stroke/pulse/[1.6,4.])
    z[6:8]=np.log(np.maximum(np.nanmean(v[2:4],1),1)/[72,18])
    z[8:10]=np.log(np.maximum(peaks[:2]-peaks[4:6],1)/np.maximum(-floors[[8,10]],1)/[4,.95])
    z[10]=np.log(max(floors[5],1)/4)
    return np.clip(z,-.30,.30)
