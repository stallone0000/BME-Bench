import warnings
import numpy as np
from network import compute_correlation, extract_roi_from_volume
from phantom import scan


def measure(pred,p,truth,labels,mask,raw):
    def rms(a):
        return np.sqrt(np.mean(np.square(a)))
    def fc(b):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            return compute_correlation(extract_roi_from_volume(b,labels))[np.triu_indices(10,1)]
    b,n = pred-truth
    return np.array([rms(b[mask]),rms(n[mask]),rms(np.diff(b,axis=-1)/p['tr']),
                     rms(fc(pred[0])-fc(truth[0])),rms(scan(pred,p)-raw)])
