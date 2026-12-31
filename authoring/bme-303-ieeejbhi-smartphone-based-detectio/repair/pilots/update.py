from pathlib import Path
s=Path('v3').read_text().replace('        ref = r','        smooth = 1.\n        ref = r').replace('trajectories(y, ref, taps, mean, w)','trajectories(y, ref, taps, mean, w, smooth)').replace('                innovation =','''                # Estimate the modulation rate from the dominant path.
                # Shorter correlation lengths call for less shrinkage.
                h = path[:,0].reshape(-1,80).mean(1)
                strength = (ref.reshape(-1,80)**2).mean(1)
                active = strength > strength.max()*.06
                slope = np.diff(h)[active[1:] & active[:-1]]
                rate = np.sqrt(np.mean(slope**2)/(np.var(h[active])+.0004)) if slope.size else 1
                smooth = np.clip((.65/max(rate,.1))**5,.08,15)
                innovation =''').replace('mean, weights):','mean, weights, smooth):').replace('step, k = 80','step, k = 60').replace('50 knots/s','15 ms spacing').replace('gram += np.kron','gram += smooth*np.kron').replace('250.]+[1600.','900.]+[5000.').replace('35.]+[180.','40.]+[200.')
s=s.replace('    # Profile regularized', '''    # Rescore promising supports with random effects per 20 ms block.
    # A short-lived direct gain change should not be fitted as an echo.
    def cross(X, t):
        Z = np.column_stack([X,t]).reshape(-1,80,14)[loud]
        return Z.transpose(0,2,1)@Z
    M = cross(white,y) + cross(raw,x)/boost**2
    # Profile regularized''')
i=s.index('        cost =')
j=s.index('    return taps',i)
s=s[:i]+'''        rank = np.argsort(-(coef*rhs).sum(1))[:12]
        T, c = S[rank], coef[rank]
        p = np.diag([150.]+[1400.]*count)
        L = M[:,T[:,:,None],T[:,None,:]]
        d = M[:,T,-1]
        v = d + (c@p)[None]
        fit = np.linalg.solve(L+p,v[...,None])[...,0]
        rss = M[:,None,-1,-1] + ((c@p)*c).sum(1) - (fit*v).sum(2)
        # Robust block deviance and model volume penalty
        volume = np.linalg.slogdet(L+p)[1] - np.linalg.slogdet(p)[1]
        cost = (80*np.log(np.maximum(1.,rss)/80) + volume).sum(0) + 10*count
        j = np.argmin(cost)
        if cost[j] < best:
            best = cost[j]
            taps, mean = T[j], c[j]
''' +s[j:]
Path('v4').write_text(s)
