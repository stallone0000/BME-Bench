import numpy as np
from scipy.signal import sosfiltfilt, butter

NAMES = ('wave', 'burst', 'motion', 'rate', 'change')
# Lower is better. Columns correspond to NAMES.
POOL = np.array([.178,.226,.0346,.236,.348])
LIMIT = np.array([.221,.265,.0466,.313,.459])


def score(estimate, pred, ref, rate, imu, fs):
    sl = slice(3*fs, -3*fs)
    def z(x):
        y = x[sl]
        return (y - y.mean()) / y.std()
    err = z(estimate) - z(ref)
    blocks = err.reshape(18, 3*fs)
    accel = sosfiltfilt(butter(4,[.5,2.8],fs=fs,btype="bandpass",output="sos"),imu,axis=0)
    # Lagged projection of the reconstruction error onto head motion
    mag = max(abs(err @ z(np.roll(v,k))) for v in accel.T for k in range(-fs//5, fs//5+1)) / len(err)
    return np.array([np.mean(err**2)**.5,
                     np.quantile(np.mean(blocks**2,axis=1)**.5,.9), mag,
                     np.mean(abs(pred-rate)), np.mean(abs(np.diff(pred-rate)))])
