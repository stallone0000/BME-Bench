import numpy as np

axes = ['wave','slope','rate','tokens','map','field']
pool = np.array([0.13, 0.288, 0.072, 0.124, 0.081, 0.59])
group = np.array([0.196, 0.44, 0.13, 0.174, 0.187, 0.971])

def bins(x):
    a = np.lib.stride_tricks.sliding_window_view(x,120)[::30]
    f = np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(120),18000)
    return np.argmax(abs(f[:,400:1801])**2,axis=1)

def rms(x):
    return np.sqrt(np.mean(x*x))

def errors(trial, decoded, C):
    ref = trial[0][0][1]
    B,L,R = [d[0][~ref] for d in decoded]
    q = np.zeros_like(B)
    result = []
    for ((args,p,target,ac),(gain,y,i,j)) in zip(trial,decoded):
        cmd,hold = args[4:6]
        v = 0.
        field = []
        for u,a,sample in zip(cmd,hold,y):
            q = u + (q-u)*(np.exp(-1/6) if u else (1-R/12)**(1/30))
            v = a*v+(1-a)*sample
            field.append(((1-q)*B+q*L)*v-32*q)
        rate = abs(bins(y)-bins(p))/10
        result.append([rms(y-p),rms(np.diff(y-p))/rms(np.diff(p)),rate.mean(),
                       rms(C[i]-C[j])/C.std(),rms((gain-target)[~ref]),
                       rms(np.array(field)-ac[:,~ref.ravel()])])
    return np.array(result)
