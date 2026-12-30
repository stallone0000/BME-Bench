import numpy as np

def band(v):
    edge = 60
    w = np.pad(v,((edge,edge),(0,0)),mode='reflect')
    freq = np.fft.rfftfreq(len(w),1/30)
    return np.fft.irfft(np.fft.rfft(w,axis=0)*((freq>=.58)&(freq<=6.5))[:,None],axis=0)[edge:-edge]

def measure(rgb,reference,response,lag):
    d = -1000*np.log(rgb.reshape(300,64,3).astype(float))
    # Remove outliers in chromaticity before inverse filtering
    d -= d.mean(2,keepdims=True)
    center = np.nanmedian(d,0)
    spread = 1.4826*np.nanmedian(abs(d-center),0)
    valid = np.all(abs(d-center)<5*spread+1,2)
    t = np.arange(300)
    for k in range(64):
        ok = valid[:,k]
        for j in range(3):
            d[:,k,j] = np.interp(t,t[ok],d[ok,k,j])
    d[1:] = (d[1:]-lag[1:,None,None]*d[:-1])/(1-lag[1:,None,None])
    basis = np.stack([response,[1,0,-1],[1,1,1]])
    a,z,_ = (d@np.linalg.inv(basis)).transpose(2,0,1)
    a,z = band(a),band(z)
    x,y = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
    H = np.stack([x**0,x,y,x*x,x*y,y*y],1)
    ref = reference.ravel()
    interp = np.linalg.pinv(H[ref]).T@H.T
    b = np.zeros(64)
    signal = np.zeros_like(a)
    for _ in range(10):
        clean = a-z*b
        field = clean[:,ref]@interp
        res = clean-field
        p = np.median(res[:,~ref],1)
        p = (p-p.mean())/p.std()
        for _ in range(3):
            gain = np.clip(p@res/300,0,11.99)
            gain[ref] = 0
            signal = p[:,None]*gain
            weight = 1/np.sqrt(1+((res-signal)/2)**2)
            p = ((res*weight)@gain)/(weight@(gain**2))
            p = (p-p.mean())/p.std()
        b = np.clip(np.sum(z*(a-field-signal),0)/(np.sum(z*z,0)+1),-1,1)
    gain = np.clip(gain,.001,11.999)
    return res.reshape(300,8,8),np.log(gain/(12-gain)).reshape(8,8)

def estimate(traces,gain,lag):
    v = traces.reshape(300,-1)
    g = gain.ravel()
    s = np.median(v[:,g>1]/g[g>1],1)
    for _ in range(5):
        w = 1/np.sqrt(1+((v-s[:,None]*g)/1.5)**2)
        s = ((w*v)@g)/(w@(g*g))
    return s
