from scipy.optimize import linear_sum_assignment


def associate(old, rows, affinity, spacing):
    n = len(old)
    parent = np.full(len(rows),-2)
    mid = (rows[:,:2]+rows[:,2:4])/2
    wh = rows[:,2:4]-rows[:,:2]
    keep = []
    for j in np.argsort(-rows[:,4],kind='stable'):
        if rows[j,4] < .255:
            break
        if any(np.linalg.norm((mid[j]-mid[k])/(wh[j]+wh[k]))<.19 for k in keep):
            continue
        keep.append(j)
    # Compete for a section once. A propagated row may only prolong itself.
    if n and keep:
        prev = np.array([p[-1,1:5] for p in old])
        last = (prev[:,:2]+prev[:,2:])/2
        size = prev[:,2:]-prev[:,:2]
        motion = np.zeros_like(last)
        for i,p in enumerate(old):
            if len(p)>1:
                motion[i] = last[i]-.5*(p[-2,1:3]+p[-2,3:5])
        delta = mid[keep][None]-last[:,None,:]
        dist = np.linalg.norm(delta-.47*motion[:,None,:],axis=2)
        ratio = np.abs(np.log(wh[keep][None]/size[:,None,:])).mean(2)
        cost = dist+1.6*ratio+1.1*(1-affinity[:,keep])
        cost += np.where((np.array(keep)<n)&(np.array(keep)!=np.arange(n)[:,None]),100,0)
        for i,p in enumerate(old):
            if len(p)>=3:
                widths = p[:,3:5]-p[:,1:3]
                if widths[-1].mean()<.82*widths.mean():
                    cost[i] += 2*(wh[keep].mean(1)>size[i].mean()*1.08)
        ii,jj = linear_sum_assignment(np.column_stack((cost,np.full((n,n),3.95))))
        for i,j in zip(ii,jj):
            if j<len(keep):
                parent[keep[j]] = i
    for j in keep:
        if j>=n and parent[j]==-2 and rows[j,4]>.305:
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
        measurements.append((z,P,.5*(h[:,1:3]+h[:,3:5])))
    shift = np.zeros((Z,2))
    for _ in range(3):
        normal = .055*np.eye(Z)
        rhs = np.zeros_like(shift)
        for z,P,x in measurements:
            residual = P@(x-shift[z])
            w = 1/(1+(residual**2).sum(1).max()/.45**2)
            normal[np.ix_(z,z)] += w*P
            rhs[z] += w*(P@x)
        shift = np.linalg.solve(normal,rhs)
    return shift


def finish(history,spacing,series):
    L = len(history)
    if L<3 or L>10:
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
    weight = np.ones(L)
    for _ in range(3):
        fit = design@np.linalg.lstsq(design*weight[:,None],xy*weight[:,None],rcond=None)[0]
        weight = 1/np.sqrt(1+((xy-fit)**2).sum(1)/.42**2)
    smoothed = .12*center+.88*(fit+shift)
    # Unknown axial phase. Marginalize both in-plane axis scales.
    phase = np.linspace(-.23,.23,61)
    profile = np.sqrt(1-(t[None]+2*phase[:,None]/L)**2)
    scale = (profile@wh)/(profile**2).sum(1,keepdims=True)
    predicted = profile[:,:,None]*scale[:,None,:]
    loss = np.log1p(((predicted-wh)/.48)**2).sum((1,2))
    model = predicted[np.argmin(loss)]
    sizes = .48*wh+.52*model
    new = np.column_stack((smoothed-sizes*.5,smoothed+sizes*.5))
    return boxes+np.clip(new-boxes,-1.7,1.7)
