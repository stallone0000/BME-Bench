import numpy as np
from scipy.signal import butter,sosfiltfilt,welch


def predict(channels):
    x = np.median(channels,axis=1)
    y = sosfiltfilt(butter(3,[.75,2.6],fs=30,output='sos',btype='bandpass'),x)
    f,p = welch(y,fs=30,nperseg=240,nfft=1800)
    rate = f[np.argmax(p*((f>=.75)&(f<=2.5)))]*60
    return np.column_stack([np.clip(y/y.std(),-6,6), np.full(len(y),rate)])
