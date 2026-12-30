from pathlib import Path
s=Path('solution/compressor.py').read_text()
i=s.index('def design')
j=s.index('def calibrate',i)
s=s[:i]+'''def local(fit,a,m):
    # Screen small changes in support by distance in space and kinetics,
    # and compare candidates only after re-equilibrating the scale masses.
    fit.power = 3
    fit.eps = .0002
    fit.penalty = 2.
    f = fit.x.reshape(-1,4,8).mean(1)
    f[:,4:] *= .5
    idx = np.argsort(-a,axis=1)[:,:2]
    a,m = refine(fit,a,m,idx,300)
    rng = np.random.default_rng(1902)
    for pos in rng.permutation(2*K):
        i,j = divmod(pos,2)
        val,grad,_ = fit.eval(a@fit.x,m)
        old = idx[i,j]
        dist = ((f-f[old])**2).sum(1)
        dist[idx[i]] = np.inf
        near = np.argsort(dist)[:20]
        gain = (fit.x[old]-fit.x[near])@grad[i]
        chosen = near[np.argmax(gain/(dist[near]+.015))]
        trial = idx.copy()
        trial[i,j] = chosen
        b = a.copy()
        b[i,chosen],b[i,old] = b[i,old],0.
        b,n = refine(fit,b,m,trial,90)
        if fit.eval(b@fit.x,n)[0] < val:
            idx,a,m = trial,b,n
    return a,m


def design(fit):
    fit.penalty = .22
    choices = [search(fit,i) for i in range(3)]
    fit.eps = 0
    choices.sort(key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    fit.power = 2
    a,m = exchange(fit,*choices[0])
    fit.w = 1/np.square([1.1,1.35,.9,1.28,.50])
    for initial in [local(fit,a,m), (a,m), *choices]:
        fit.power = 14
        b,n = finish(fit,*initial)
        if np.max(np.abs(expnorm(n[:K])@features(b@fit.x)-fit.center)) < 1e-10:
            return b,n
    raise RuntimeError("no feasible support")


'''+s[j:]
s=s.replace('range(22)','range(26)').replace('fit.eps = .0004','fit.eps = .0004').replace('trial,120','trial,95').replace('[:,:2],160','[:,:2],125')
Path('solution/compressor.py').write_text(s)
