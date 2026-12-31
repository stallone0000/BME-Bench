from pathlib import Path
p=Path('solution/tracker.py')
s=p.read_text()
s=s[:s.index('def sync_tool')]+s[s.index('def observe'):]
i=s.index('    r = np.nan_to_num')
j=s.index('def fit',i)
s=s[:i]+'''    # Each head is a separate packet. Reassociate a stale packet with
    # its exposure pose when neighbouring packets also support a delay.
    valid = np.isfinite(y[...,0])
    t,cam = np.indices((n,2))
    if it >= 3:
        costs = []
        for k in range(4):
            e = np.nan_to_num(y-pred[np.maximum(t-k,0),cam])
            loss = np.sum(valid*np.minimum(np.sum(e*e,axis=-1)/sigma**2,20),axis=-1)
            loss[:k] = 120
            costs.append(loss+.95*uniform_filter1d(loss,3,axis=0)+(17 if k else 0))
        delayed = np.argmin(costs,axis=0)
        t = np.maximum(t-delayed,0)
    r = np.nan_to_num(y-pred[t,cam])
    d2 = np.sum(r*r,axis=-1)
    radius = max(4*sigma,12*.57**it)
    w = valid/(1+(d2/radius**2)**(1 if it<6 else 3))/sigma**2
    wt = np.zeros_like(w)
    wr = np.zeros_like(r)
    np.add.at(wt,(t,cam),w)
    np.add.at(wr,(t,cam),w[...,None]*r)
    JW = J*np.repeat(wt.reshape(n,1,-1),2,axis=-1)
    return JW@J.swapaxes(1,2), (J@wr.reshape(n,-1,1))[...,0]


'''+s[j:]
s=s.replace('iteration):','iteration, profile=False):').replace('    A = np.zeros','    g = g.copy()\n    A = np.zeros')
s=s.replace('1/.18**2','1/.32**2').replace('.004,.004,.003,.0025,.0025,.0025,.0025,.005,.005','.002,.002,.0015,.0012,.0012,.0012,.0012,.003,.003')
s=s.replace('    return q+S*(u[:,0]-u[:,1:]@m).reshape(n,9)','''    delta = u[:,0]-u[:,1:]@m
    if profile:
        # Twice the minimized negative log posterior up to terms that
        # are constant over the clock hypotheses.
        return np.sum(w*error**2)-g.ravel()@delta-h@m
    return q+S*delta.reshape(n,9)''')
a=s.index('        if it == 5:')
b=s.index('        q = fit',a)
s=s[:a]+'''        H,g = observe(pixels,q,f,baseline,sigma,it)
        if it == 5:
            # Profile the full stereo fit, including wrist corrections
            # and calibration, at each distal clock.
            def select(tool):
                steps[:,6:] = np.diff(clean[tool:tool+n,6:]/S[6:],axis=0)
                slips[:,6:] = shock[tool:tool+n-1,None]
            costs = []
            for tool in range(7):
                select(tool)
                costs.append(fit(q,H,g,steps,slips,False,it,profile=True))
            select(np.argmin(costs))
'''+s[b:]
p.write_text(s)
