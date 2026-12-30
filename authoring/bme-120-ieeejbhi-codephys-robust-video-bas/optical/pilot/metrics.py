import numpy as np

names = ['wave','slope','rate','codes','map','peak_rate','amplitude','step','peak_map']
pool = np.array([.130,.263,.1445,.170,.0945])
group = np.array([.190,.490,.330,.200,.300])
peak = np.array([.9,2.45,2.,1.30])

def bins(x):
    w = np.array([x[k:k+120] for k in range(0,181,30)])
    w = (w-w.mean(1,keepdims=True))*np.hanning(120)
    return (abs(np.fft.rfft(w,18000)[:,400:1801])**2).argmax(1)

def rms(x):
    return np.sqrt(np.mean(x*x))

def errors(p,y,j,i,C,d):
    r = abs(bins(y)-bins(p))/10
    return np.array([rms(y-p), rms(np.diff(y-p))/rms(np.diff(p)),
        r.mean(), rms(C[i]-C[j])/C.std(),rms(d),r.max(),abs(y).max(),
        abs(np.diff(y)).max(),abs(d).max()])
