    # Estimate unpaired echoes by matching pursuit on the residual.
    def deposit(target, t, packet, sign):
        i = int(t)
        f = t-i
        target[:,i-32:i+33] += sign*(1-f)*packet
        target[:,i-31:i+34] += sign*f*packet

    original = x.copy()
    for t,amp,ori in zip(e,b,v):
        deposit(x,t,amp*k[1,0]+ori*k[1,1],-1)
    h = k[0].reshape(2,-1)
    corr = np.array([fftconvolve(x,m[:,::-1],mode='same',axes=1).sum(0)
                     for m in k[0]])
    energy = (corr*np.linalg.solve(h@h.T,corr)).sum(0)
    for t in c:
        start = round(t)+43
        loc = start+np.argmax(energy[start:start+26])
        if energy[loc] < 60:
            continue
        et, amp, ori = fit(loc,k[0])
        if .18 <= amp <= 1.05 and abs(ori) <= 1.25*amp:
            deposit(original,et,amp*k[0,0]+ori*k[0,1],-1)
    x = original
    e,b,v = np.array([fit(t,k[1]) for t in secondary[indices]]).T
