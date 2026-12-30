import numpy as np
def measure(rgb,reference,response,lag):
    d = -1000*np.log(rgb.astype(float))
    a = (d[...,1]-d[...,::2].mean(-1))/(1-response[::2].mean())
    a -= np.nanmean(a,0)
    a -= np.median(a[:,reference],1)[:,None,None]
    return np.nan_to_num(a),np.zeros((8,8))
def estimate(traces,gain,lag):
    y = np.median(traces[:,gain>0],1)
    f = np.fft.rfftfreq(300,1/30)
    return np.fft.irfft(np.fft.rfft(y)*((f>=.6)&(f<=5)))
