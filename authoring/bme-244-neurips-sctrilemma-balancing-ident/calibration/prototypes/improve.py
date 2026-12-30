s=open('method.py').read()
s=s.replace('1.8,1.8,1.8,11.', '2.,2.,2.,12.')
s=s.replace('            for it in range(iterations):','''            frac = .09
            for it in range(iterations):''')
s=s[:s.index('                # count score')]+'''                # A zero can also be a failed capture. Profile out library size
                # using the expected mass of probes with active detection.
                phi = 32.
                for _ in range(2):
                    erased = np.where(x==0, 1/(1+(1-frac)/frac *
                                           (1+mu/phi)**(-phi)),0)
                    frac = np.clip(erased.mean(),.02,.25)
                    mu = prob*depth/(1-(erased*prob).sum(1,keepdims=True))
                wt = 1/(1+mu/phi)
                info = mu*wt*(1-erased)
                score = x*wt-info
''' + s[s.index('                # profile'):]
s=s.replace('cost = ((np.sqrt(prob)-root)**2).sum(1)','''cost = (np.log1p(mu/phi)*(phi+x)-x*np.log(mu)).sum(1)
                    cost += (np.log1p(-erased)).sum(1)
                    cost += .5*((param-prior)**2*prec).sum(1)''')
s=s.replace('3*gain)/(aggregate(info)+cm+3)', '2*gain)/(aggregate(info)+cm+2)')
s=s.replace('prior[:,3] = .72*track','''prior[:,3] = .56*track+.44*(aggregate(track[:,None])[:,0]/(n/B))[block]''')
s=s.replace('prior.copy(),prior,7,True','prior.copy(),prior,10,True')
s=s.replace('        candidates = starts()', '''        groups = block//2
        freq = aggregate(np.ones((n,1)),groups,B//2)
        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
        candidates = starts()''')
s=s.replace('range(3):','range(4):')
s=s.replace('        a,p,_ = fit(label,a,prior,8,True)', '''        for _ in range(2):
            a,p,_ = fit(label,a,prior,8,True)
            prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
            prior[:,3] = .80*track+.20*(aggregate(a[:,3:4])[:,0]/(n/B))[block]''')
open('joint.py','w').write(s)
