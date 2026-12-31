def regularize(c, raw, ok):
    base = smooth_fill(c,raw,ok,1.)
    past = c['history']-c['plan']
    if len(past):
        prior = past[-1:]*min(1.5, c['fx'][0]/[1,3,5,8,10,12][len(past)-1])
    else:
        prior = np.zeros_like(base)
    y = base
    for outer in range(3):
        conf = ok/(1+((raw-y)/.72)**4)
        pred = prior + blur(conf*(y-prior),2.3)/blur(conf,2.3).clip(.01)
        if not outer:
            y = np.where(ok,y,pred)
        for _ in range(26):
            d = np.roll(y,1,2)+np.roll(y,-1,2)-2*y
            grad = np.roll(d,1,2)+np.roll(d,-1,2)-2*d
            e = np.diff(y,n=2,axis=1)
            grad[:,:-2] += .8*e
            grad[:,1:-1] -= 1.6*e
            grad[:,2:] += .8*e
            y = y+.068*(conf*(raw-y)+.21*(pred-y)-.84*grad)
    return y


