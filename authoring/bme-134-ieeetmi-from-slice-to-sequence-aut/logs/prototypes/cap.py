    # Compare an observed pole with an unfinished profile. Fit sub-slab
    # phase and both radii without assuming a known contrast or orientation.
    closed = np.zeros(n,dtype=bool)
    for i,p in enumerate(old):
        L = len(p)
        if L<3:
            continue
        w = p[:,3:5]-p[:,1:3]
        if L>=9:
            closed[i] = True
            continue
        if w[-1].mean()>.94*w.mean(1).max():
            continue
        lengths = np.arange(L,10)[:,None,None]
        t = (2*np.arange(L)+1+np.linspace(-.42,.42,11)[:,None])/lengths-1
        b = np.sqrt(1-t*t)
        scales = (b@w)/(b*b).sum(-1,keepdims=True)
        err = b[...,None]*scales[:,:,None,:]-w
        losses = np.log1p((err/.48)**2).sum((-1,-2)).min(-1)
        closed[i] = losses[0]+.5 < min(losses[1:])
