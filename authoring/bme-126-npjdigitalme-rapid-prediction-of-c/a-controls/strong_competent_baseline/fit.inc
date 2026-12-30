
    def observations(self,x,focus=None):
        # Differentiate the active shortest-path trees, including the dependence
        # of each edge on all the preceding recovery updates.
        c = self.c
        s,g = x[:6],x[6:]
        base,scale = self.B@s,self.F@g
        h = np.zeros(self.n)
        dh = np.zeros((self.n,12))
        times,jac = [],[]
        sites = c['probes'] if focus is None else np.r_[focus,c['probes']]
        for k,site in enumerate(np.r_[sites,c['train']]):
            if k>=len(sites):
                p = expit((c['apd']+t-c['gaps'][k-len(sites)])/24)
                h = .45*h+.55*p
                dh = .45*dh+(.55/24*p*(1-p))[:,None]*D
            load = h*scale
            self.update(base,load)
            t,parent = dijkstra(self.G,indices=site,return_predecessors=True)
            t += 6
            parent[site] = site
            edge = self.index[self.nodes,parent]
            dl = scale[:,None]*dh
            dl[:,6:] += h[:,None]*self.F
            D = (.5*base[edge])[:,None]*(dl+dl[parent])
            D[:,:6] += self.B[edge]*(1+.5*(load+load[parent]))[:,None]
            D[site] = 0.
            # Parallel path sums by doubling the ancestor stride.
            while np.any(parent!=site):
                D += D[parent]
                parent = parent[parent]
            times.append(t[c['contacts']])
            jac.append(D[c['contacts']])
        return np.stack(times,1),np.stack(jac,1)


def clocks(residual,prior,scale):
    a = np.median(residual,axis=1)
    for _ in range(4):
        w = 1/(1+((residual-a[:,None])/scale)**2)
        diag = np.diag(prior)
        a = (np.sum(w*residual,1)-(prior@a-diag*a)*scale**2)/(w.sum(1)+diag*scale**2)
    return a


def fit(wall):
    c = wall.c
    pts = c['xyz'][c['contacts']]
    kernel = np.exp(-np.sum((pts[:,None]-pts)**2,2)/200)
    prec = np.linalg.inv(34*(.72*kernel+.28*np.eye(len(pts))))
    x = np.r_[np.ones(6),np.full(6,.39)]
    banks = c['route']
    beta = np.zeros((6,8))
    k = np.arange(6)
    focus = None
    for width in [16,10,7,5,4,3,2.3,1.9,1.7,1.6,1.5,1.5,1.5,1.5,1.5,1.5]:
        t,J = wall.observations(x,focus)
        raw = c['telemetry']-t[:,-6:]
        # Alternate robust bank alignment and common contact alignment.
        for _ in range(2):
            rr = raw-beta[k,banks]
            target = raw-np.median(rr,1)[:,None]
            for b in k:
                for j in np.unique(banks[:,b]):
                    beta[b,j] = np.median(target[banks[:,b]==j,b])
            beta -= beta.mean(1,keepdims=True)
        obs = raw-beta[k,banks]
        if width<=1.9 and focus is None:
            a = clocks(obs,prec,1.6)
            wall.G.data[:] = (wall.B@x[:6])[wall.order]
            trial = 6+dijkstra(wall.G,indices=c['foci'])[:,c['contacts']]
            r = c['picks'][None,:,0,:]-(trial+a)[:,:,None]
            score = np.log1p((np.min(abs(r),axis=2)/1.6)**2).sum(1)
            focus = c['foci'][score.argmin()]
            t,J = wall.observations(x,focus)
        a = clocks(obs,prec,min(2.,width))
        r = c['picks'][:,6-t.shape[1]:]-t[:,:-6,None]
        z = abs(r-a[:,None,None])
        y = np.take_along_axis(r,z.argmin(2)[:,:,None],axis=2)[:,:,0]
        w = .55/(1+(z.min(2)/width)**2)
        if width>4:
            y = r.mean(2)
            w *= .35
        wt = 1/(1+((obs-a[:,None])/width)**2)
        if width<=1.6:
            wt = expit(4.7-.5*((obs-a[:,None])/.97)**2)
            w = .61*expit(3.2-.5*(z.min(2)/1.19)**2)
        W = np.hstack([w,wt])
        Y = np.hstack([y,obs])
        V = (J*W[:,:,None]).sum(1)
        H = J.reshape(-1,12)
        rhs = np.column_stack([V,(W*Y).sum(1)])
        M = np.diag(W.sum(1))+min(2,width*.6)**2*prec
        corr = np.linalg.solve(M,rhs)
        A = H.T@(W.ravel()[:,None]*H)-V.T@corr[:,:12]
        b = H.T@(W*Y).ravel()-V.T@corr[:,-1]
        reg = width**2*np.r_[np.full(6,1.5),np.full(6,6.)]
        delta = np.linalg.solve(A+np.diag(reg),b+reg*(np.r_[np.ones(6),np.full(6,.39)]-x))
        x += delta
        x[:6] = np.clip(x[:6],np.sqrt(.5),np.sqrt(10))
        x[6:] = np.clip(x[6:],0,.8)
    t,_ = wall.observations(x,focus)
    obs = c['telemetry']-t[:,-6:]-beta[k,banks]
    a = clocks(obs,prec,1.5)
    r = c['picks']-t[:,:3,None]
    for _ in range(4):
        z = abs(r-a[:,None,None])
        y = np.take_along_axis(r,z.argmin(2)[:,:,None],axis=2)[:,:,0]
        w = .61*expit(3.2-.5*(z.min(2)/1.19)**2)
        wt = expit(4.7-.5*((obs-a[:,None])/.97)**2)
        diag = np.diag(prec)
        a = ((w*y).sum(1)+(wt*obs).sum(1)-.85**2*(prec@a-diag*a))/(w.sum(1)+wt.sum(1)+.85**2*diag)
    z = abs(r-a[:,None,None])
    ranks = np.where(z.min(2)<2.34,z.argmin(2),-1)
    return focus,np.clip(x[:6]**-2,.1,2),x[6:],a,beta,ranks
