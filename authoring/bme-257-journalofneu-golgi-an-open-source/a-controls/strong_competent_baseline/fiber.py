def excitability(peak, study, state):
    r,t,bias = state
    # Conditional refit using the exact segmented peak, with a Huber
    # weight for misidentified events and weak diameter pooling.
    width = study['width'][:,None,:]
    measured = study['measured']
    d = study['diameter']
    log_y = np.log(measured*peak)-bias[:,None,:]
    for _ in range(4):
        tau = np.exp(t)[None,:,None]
        slope = tau/(tau+width)
        resid = log_y - np.log1p(tau/width) - r[None,:,None]
        weight = np.nan_to_num(1/np.maximum(1,np.abs(resid)/.065))
        q = weight*np.nan_to_num(resid)
        def total(x):
            return x.sum((0,2))
        a = total(weight)+.039
        b = total(slope*weight)
        c = total(slope*slope*weight)+.039
        u = total(q)+.039*(np.log(10*(8/d)**1.3)-r)
        v = total(slope*q)+.039*(np.log(155*(8/d)**.55)-t)
        r += (u*c-v*b)/(a*c-b*b)
        t += (v*a-u*b)/(a*c-b*b)
    return np.clip(np.exp(r),.5,180), np.clip(np.exp(t),15,1200)
