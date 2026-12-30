import numpy as np

axes = ['wave','slope','rate','tokens','map','field']
pool = np.array([0.13, 0.281, 0.07, 0.124, 0.048, 0.59])
group = np.array([0.1515, 0.335, 0.0922, 0.1444, 0.0758, 0.69])

def bins(x):
    a = np.lib.stride_tricks.sliding_window_view(x,120)[::30]
    f = np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(120),18000)
    return np.argmax(abs(f[:,400:1801])**2,axis=1)

def rms(x):
    return np.sqrt(np.mean(x*x))

def errors(trial, decoded, C):
    ref = trial[0][0][1]
    B,L,R = [d[0][~ref] for d in decoded]
    # One-second recovery has the same units as the two gain measurements.
    # Use the true gain span to isolate the release parameter in this error.
    span = (trial[0][2] - trial[1][2])[~ref]
    q = np.zeros_like(B)
    result = []
    for e,((args,p,target,ac),(gain,y,i,j)) in enumerate(zip(trial,decoded)):
        cmd,hold = args[4:6]
        v = 0.
        field = []
        for u,a,sample in zip(cmd,hold,y):
            q = u + (q-u)*(np.exp(-1/6) if u else (1-R/12)**(1/30))
            v = a*v+(1-a)*sample
            field.append(((1-q)*B+q*L)*v-32*q)
        rate = abs(bins(y)-bins(p))/10
        d = (gain-target)[~ref]
        if e == 2:
            d = d * span / 12
        result.append([rms(y-p),rms(np.diff(y-p))/rms(np.diff(p)),rate.mean(),
                       rms(C[i]-C[j])/C.std(),rms(d),
                       rms(np.array(field)-ac[:,~ref.ravel()])])
    return np.array(result)
