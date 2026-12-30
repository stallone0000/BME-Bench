import numpy as np
axes = ['waveform','slope','rate','codes','map','field']
limits = np.array([[.130,.281,.070,.124,.048,.590],[.1515,.335,.0922,.1444,.0758,.69]])
def rms(x):
    return np.sqrt(np.mean(x*x))

def rate(y):
    a = np.lib.stride_tricks.sliding_window_view(y,120)[::30]
    z = np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(120),18000)
    return (abs(z[:,400:1801])**2).argmax(1)

def signal(y,p,i,j,K):
    return [rms(y-p),rms(np.diff(y-p))/rms(np.diff(p)),np.mean(abs(rate(y)-rate(p)))/10,rms(K[i]-K[j])/K.std()]

def reduce_errors(errors):
    x = np.asarray(errors).reshape(6,6,3,6)
    return np.vstack([x.mean((0,1,2)),(2*x.mean((1,2))+np.maximum(x.mean(1).max(1),x.mean(2).max(1)))/3])
