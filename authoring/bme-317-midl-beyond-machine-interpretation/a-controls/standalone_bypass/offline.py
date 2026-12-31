"""Standalone offline input (.npz with raw, marks), output beat stack."""
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

if __name__ == '__main__':
    data = np.load(sys.argv[1])
    x = sosfiltfilt(butter(3,[.65,36],fs=250,btype='bandpass',output='sos'),data['raw'])
    beat = np.stack([sig[:,m[:,None]+np.arange(-60,96)].transpose(1,0,2)
                     for sig,m in zip(x,data['marks'])])
    mat = np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1.]])
    beat[:,:,:6] = (mat@np.linalg.pinv(mat))@beat[:,:,:6]
    np.save(sys.argv[2],beat)
