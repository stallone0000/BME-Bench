import numpy as np

axes = ['wave','slope','rate','tokens','map','peak_rate','amplitude','step','peak_map']
pool = np.array([.117,.228,.120,.165,.076])
group = np.array([.131,.250,.171,.186,.132])
peak = np.array([.5,2.40,1.92,.55])

def bins(x):
    a = np.lib.stride_tricks.sliding_window_view(x,120)[::30]
    f = np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(120),18000)
    return np.argmax(abs(f[:,400:1801])**2,axis=1)

def rms(x):
    return np.sqrt(np.mean(x*x))

def errors(p,y,C,i,j,d):
    rate = abs(bins(y)-bins(p))/10
    return np.array([rms(y-p),rms(np.diff(y-p))/rms(np.diff(p)),rate.mean(),
                     rms(C[i]-C[j])/C.std(),rms(d),rate.max(),max(abs(y)),
                     max(abs(np.diff(y))),abs(d).max()])
