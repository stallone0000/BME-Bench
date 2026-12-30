import numpy as np
from scipy.signal import butter,sosfiltfilt

def recover(s):
    # Instantaneous joint log-linear demixing with a static spectral pass band.
    od = -1000*np.log(np.maximum(s["video"],1e-10)/s["flat"])
    a = np.eye(4)[s["zone"]][:,:,None,:]*s["sensitivity"][...,None]
    d = np.concatenate([a,s["modes"]],axis=3).reshape(1024,-1)
    w = np.maximum(s["sigma"],.1)**-2*(s["sigma"]>0)
    lhs = w.reshape(160,1,-1)*d.T
    params = np.linalg.solve(lhs@d+.001*np.eye(d.shape[1]),lhs@od.reshape(160,-1,1))
    sos = butter(3,[.65,5.5],btype="bandpass",fs=30,output="sos")
    return np.clip(sosfiltfilt(sos,params[:,:4,0],axis=0),-3,3)

def read_rate(pulse):
    v = pulse.mean(1)*np.hanning(160)
    peak = abs(np.fft.rfft(v,1800))[40:201].argmax()+40
    return np.full(120,float(peak))
