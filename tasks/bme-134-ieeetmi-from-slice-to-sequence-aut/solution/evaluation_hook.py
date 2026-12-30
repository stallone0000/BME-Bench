from scipy.optimize import linear_sum_assignment


def associate(old, rows, affinity, spacing):
    n = len(old)
    parent = np.full(len(rows),-2)
    mid = (rows[:,:2]+rows[:,2:4])/2
    wh = rows[:,2:4]-rows[:,:2]
    # Compare an observed pole with an unfinished profile. Fit sub-slab
    # phase and both radii without assuming a known contrast or orientation.
    closed = np.zeros(n,dtype=bool)
    for i,p in enumerate(old):
        L = len(p)
        if L<3:
            continue
        w = p[:,3:5]-p[:,1:3]
        if L>9:
            continue
        if L==9 and w[-1].mean()<.86*w.mean():
            closed[i] = True
            continue
        if L==9 or w[-1].mean()>.94*w.mean(1).max():
            continue
        lengths = np.arange(L,10)[:,None,None]
        t = (2*np.arange(L)+1+np.linspace(-.42,.42,11)[:,None])/lengths-1
        b = np.sqrt(1-t*t)
        scales = (b@w)/(b*b).sum(-1,keepdims=True)
        err = b[...,None]*scales[:,:,None,:]-w
        losses = np.log1p((err/.48)**2).sum((-1,-2)).min(-1)
        closed[i] = losses[0]+.5 < min(losses[1:])
    keep = []
    for j in np.argsort(-rows[:,4],kind='stable'):
        if rows[j,4] < .22:
            break
        if (j<n and closed[j]) or (wh[j].max()<3.25 and rows[j,4]<.45):
            continue
        if any(np.linalg.norm((mid[j]-mid[k])/(wh[j]+wh[k]))<.19 for k in keep):
            continue
        keep.append(j)
    # Compete for a section once. A propagated row may only prolong itself.
    if n and keep:
        prev = np.array([p[-1,1:5] for p in old])
        last = (prev[:,:2]+prev[:,2:])/2
        size = prev[:,2:]-prev[:,:2]
        delta = mid[keep][None]-last[:,None,:]
        near = np.argmin(np.linalg.norm(delta,axis=2),axis=1)
        jump = np.median(delta[np.arange(n),near],axis=0)
        jump = np.clip(jump,-2.2,2.2)
        dist = np.linalg.norm(delta-jump,axis=2)
        ratio = np.abs(np.log(wh[keep][None]/size[:,None,:])).mean(2)
        cost = dist+1.6*ratio+1.1*(1-affinity[:,keep])
        cost += np.where((np.array(keep)<n)&(np.array(keep)!=np.arange(n)[:,None]),100,0)
        cost[closed] += 100
        for i,p in enumerate(old):
            if len(p)>=3:
                widths = p[:,3:5]-p[:,1:3]
                if widths[-1].mean()<.82*widths.mean():
                    cost[i] += 2.7*(wh[keep].mean(1)>size[i].mean()*1.08)
        ii,jj = linear_sum_assignment(np.column_stack((cost,np.full((n,n),6.4))))
        for i,j in zip(ii,jj):
            if j<len(keep):
                parent[keep[j]] = i
    for j in keep:
        if j>=n and parent[j]==-2 and rows[j,4]>.235:
            parent[j] = -1
    return parent


def motion_field(series):
    # A common arbitrary motion vector per plane plus a separate oblique
    # line per object. Project out the nuisance lines before inversion.
    Z = 1+int(max(h[-1,0] for h in series))
    measurements = []
    for h in series:
        L = len(h)
        if L<3:
            continue
        t = np.linspace(-1,1,L)
        P = np.eye(L)-1/L-np.outer(t,t)/(t@t)
        z = h[:,0].astype(int)
        precision = np.clip(np.median(h[:,5]), .25, 1.) ** 2
        measurements.append((z,P,precision,.5*(h[:,1:3]+h[:,3:5])))
    shift = np.zeros((Z,2))
    # Estimate shared motion before judging any track against it. A real
    # step otherwise looks like an outlier on every track spanning it.
    for iteration in range(3):
        normal = .001*np.eye(Z)
        rhs = np.zeros_like(shift)
        for z,P,precision,x in measurements:
            w = precision
            if iteration:
                residual = P @ (x - shift[z])
                w = precision / (1 + (residual**2).sum(1).max() / .25**2)
            normal[np.ix_(z,z)] += w*P
            rhs[z] += w*(P@x)
        shift = np.linalg.solve(normal,rhs)
    return shift


def finish(history,spacing,series):
    L = len(history)
    if L<3 or L>9:
        return
    boxes = history[:,1:5]
    wh = boxes[:,2:]-boxes[:,:2]
    center = .5*(boxes[:,2:]+boxes[:,:2])
    if wh[[0,-1]].mean()>.85*wh[1:-1].mean():
        return
    shift = motion_field(series)[history[:,0].astype(int)]
    t = (np.arange(L)-(L-1)/2)*2/L
    design = np.column_stack([np.ones(L),t])
    xy = center-shift
    # Confidence falls when a nearby edge contaminates the section fit.
    base = history[:,5]**1.5
    weight = base
    for _ in range(3):
        fit = design@np.linalg.lstsq(design*weight[:,None],xy*weight[:,None],rcond=None)[0]
        weight = base/np.sqrt(1+((xy-fit)**2).sum(1)/.65**2)
    smoothed = fit + shift
    # Unknown axial phase. Marginalize both in-plane axis scales.
    phase = np.linspace(-.25,.25,101)
    profile = np.sqrt(1-(t[None]+2*phase[:,None]/L)**2)
    scale = (profile@wh)/(profile**2).sum(1,keepdims=True)
    predicted = profile[:,:,None]*scale[:,None,:]
    loss = np.log1p(((predicted-wh)/.48)**2).sum((1,2))
    model = predicted[np.argmin(loss)]
    # Compensate for slight edge expansion from suppressing bright neighbors.
    sizes = .9996 * (.32*wh + .68*model)
    new = np.column_stack((smoothed-sizes*.5,smoothed+sizes*.5))
    # The input section is in bounds, but its fitted extent can overhang.
    corrected = boxes + np.clip(new - boxes, -2., 2.)
    return np.clip(corrected, 0., [144., 120., 144., 120.])
