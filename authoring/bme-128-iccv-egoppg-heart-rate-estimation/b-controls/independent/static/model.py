import numpy as np
def forward(dc,weighted,support,quality,imu,fs):
    return np.median(weighted/support,axis=(1,2))/quality
