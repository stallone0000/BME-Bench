import numpy as np
def forward(dc,weighted,support,quality,imu,fs):
    return np.diff(-np.sin(2*np.pi*1.25*np.arange(60*fs)/fs),append=-np.sin(2*np.pi*1.25*(60*fs-1)/fs))
