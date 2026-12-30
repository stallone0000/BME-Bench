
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
    # 42 independent bank contrasts. The eighth bank closes the reference.
    route = c['route']
    design = np.vstack([np.eye(7),-np.ones(7)])
    block = np.zeros((*route.shape,42))
    for k in range(6):
        block[:,k,7*k:7*k+7] = design[route[:,k]]
    def augment(J):
        return np.concatenate([J,np.pad(block,((0,0),(J.shape[1]-6,0),(0,0)))],axis=2)
    def bank():
        return theta.reshape(6,7)@design.T
    theta = np.zeros(42)
    focus = None
    for width in [16,10,7,5,4,3,2.3,1.9,1.7,1.6,1.5,1.5,1.5,1.5,1.5,1.5]:
        t,J = wall.observations(x,focus)
        obs = c['telemetry']-t[:,-6:]-block@theta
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
        J = augment(J)
        V = (J*W[:,:,None]).sum(1)
        H = J.reshape(-1,54)
        rhs = np.column_stack([V,(W*Y).sum(1)])
        M = np.diag(W.sum(1))+min(2,width*.6)**2*prec
        corr = np.linalg.solve(M,rhs)
        A = H.T@(W.ravel()[:,None]*H)-V.T@corr[:,:54]
        b = H.T@(W*Y).ravel()-V.T@corr[:,-1]
        reg = width**2*np.r_[np.full(6,1.5),np.full(6,6.)]
        A[:12,:12] += np.diag(reg)
        b[:12] += reg*(np.r_[np.ones(6),np.full(6,.39)]-x)
        ridge = min(width,4)**2*.06
        A[12:,12:] += np.eye(42)*ridge
        b[12:] -= ridge*theta
        delta = np.linalg.solve(A,b)
        theta += delta[12:]
        x += delta[:12]
        x[:6] = np.clip(x[:6],np.sqrt(.5),np.sqrt(10))
        x[6:] = np.clip(x[6:],0,.8)
    # At this point some electrograms still have several plausible
    # explanations. Integrate over the common clock, using all nine traces.
    prob = np.clip(.5+np.mean(c['picks']-t[:,:3,None]-a[:,None,None])/15,.15,.85)
    for spread in [.60,.49,.40,.36,.32]:
        t,J = wall.observations(x,focus)
        r = c['picks']-t[:,:3,None]
        obs = c['telemetry']-t[:,3:]-block@theta
        a,labels,Y,W = posterior(obs,r,prob,prec,a,spread)
        J = augment(J)
        V = (J*W[:,:,None]).sum(1)
        H = J.reshape(-1,54)
        rhs = np.column_stack([V,(W*Y).sum(1)])
        M = np.diag(W.sum(1))+prec
        corr = np.linalg.solve(M,rhs)
        A = H.T@(W.ravel()[:,None]*H)-V.T@corr[:,:54]
        b = H.T@(W*Y).ravel()-V.T@corr[:,-1]
        delta = np.linalg.solve(A+np.diag(np.r_[np.full(12,5.),np.full(42,.05)]),b)
        theta += delta[12:]
        x += delta[:12]
        x[:6] = np.clip(x[:6],np.sqrt(.5),np.sqrt(10))
        x[6:] = np.clip(x[6:],0,.8)
    t,_ = wall.observations(x,focus)
    obs = c["telemetry"]-t[:,3:]-block@theta
    r = c["picks"]-t[:,:3,None]
    a,labels,_,_ = posterior(obs,r,prob,prec,a,.10)
    return focus,np.clip(x[:6]**-2,.1,2),x[6:],a,bank(),labels


def posterior(obs,r,p,prec,a,width):
    # Quadrature centered on robust telemetry times. A small contamination
    # term keeps the softened support differentiable under a bad initial fit.
    step = .15 if width>=.18 else .095
    grid = np.median(obs,1)[:,None]+np.arange(-5.,5.01,step)
    if width==.10:
        grid = np.concatenate([grid,np.arange(-26.,26.1,.24)[None,:]+np.zeros_like(a[:,None])],1)
    x = obs[:,None]-grid[:,:,None]
    norm = .84/.85/2.5066*np.exp(-.5*(x/.85)**2)
    mix = norm+.16/48
    u = r[:,None]-grid[:,:,None,None]
    distance = np.abs(u)
    excess = u-np.sign(u)*np.clip(distance,2.2,19.)
    soft = np.exp(-.5*(excess/width)**2)
    clutter = np.where(u>0,p,1-p)*(.000001+soft)/16.8
    odds = (.84/3/1.05/2.5066)*np.exp(-.5*(u/1.05)**2)/clutter
    denom = odds.sum(3)+.16
    rank = odds/denom[:,:,:,None]
    diag = np.diag(prec)
    pred = a-(prec@a)/diag
    lp = -.5*diag[:,None]*(grid-pred[:,None])**2
    mass = np.exp(lp-lp.max(1,keepdims=True))
    mass *= np.prod(mix,2)*np.prod(denom*clutter.prod(3),2)
    mass /= mass.sum(1,keepdims=True)
    mean = (mass*grid).sum(1)
    labels = (mass[:,:,None,None]*rank).sum(1)
    z = np.where(labels.max(2) > 1-labels.sum(2),labels.argmax(2),-1)
    wt = (mass[:,:,None]*norm/mix).sum(1)/.85**2
    # Include clutter boundary gradients in the local normal equations.
    edge = mass[:,:,None,None]*(1-rank)*(soft/(soft+.000001))*(excess!=0)/width**2
    w = labels.sum(2)/1.05**2+edge.sum((1,3))
    y = (labels*r).sum(2)/1.05**2+(edge*(grid[:,:,None,None]+excess)).sum((1,3))
    return mean,z,np.hstack([y/np.maximum(w,1e-14),obs]),np.hstack([w,wt])
