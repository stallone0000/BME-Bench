from scipy.optimize import linear_sum_assignment


def associate(old,rows,affinity,spacing):
    n = len(old)
    out = np.full(len(rows),-2)
    center = .5*(rows[:,:2]+rows[:,2:4])
    width = rows[:,2:4]-rows[:,:2]
    keep = []
    for k in np.argsort(-rows[:,4]):
        if rows[k,4]<.32:
            break
        if any(np.linalg.norm((center[k]-center[j])/(width[k]+width[j]))<.21 for j in keep):
            continue
        keep.append(k)
    if n and keep:
        # Damped constant-velocity forecasts and one-to-one assignment
        cost = np.full((n,len(keep)+n),4.2)
        prev = np.array([.5*(p[-1,1:3]+p[-1,3:5]) for p in old])
        disp = center[keep][None]-prev[:,None]
        nearest = np.argmin(np.linalg.norm(disp,axis=2),axis=1)
        common = np.median(disp[np.arange(n),nearest],axis=0).clip(-2,2)
        for i,p in enumerate(old):
            wh = p[:,3:5]-p[:,1:3]
            xy = .5*(p[:,3:5]+p[:,1:3])
            v = np.zeros(2)
            for dv in np.diff(xy,axis=0):
                v = .57*dv+.43*v
            pred = xy[-1]+.15*v+common
            ratio = np.abs(np.log(width[keep]/wh[-1])).mean(1)
            distance = np.linalg.norm(center[keep]-pred,axis=1)
            penalty = 1.5*(len(p)>=3 and wh[-1].mean()<.80*wh.mean())*(width[keep].mean(1)>wh[-1].mean())
            cost[i,:len(keep)] = (distance+1.75*ratio+1.25*(1-affinity[i,keep])+penalty+
                                  100*((np.array(keep)<n)&(np.array(keep)!=i)))
        for i,col in zip(*linear_sum_assignment(cost)):
            if col<len(keep):
                out[keep[col]] = i
    for j in keep:
        if j>=n and out[j]==-2 and rows[j,4]>.37:
            out[j] = -1
    return out


def finish(history,spacing,series):
    L = len(history)
    if L<3 or L>10:
        return
    boxes = history[:,1:5]
    wh = boxes[:,2:]-boxes[:,:2]
    mid = (boxes[:,:2]+boxes[:,2:])/2
    if wh[[0,-1]].mean()>.85*wh[1:-1].mean():
        return
    t = np.linspace(-1,1,L)
    D = np.column_stack((np.ones(L),t,t*t))
    P = D@np.linalg.pinv(D)
    widths = .85*np.sqrt((P@(wh*wh)).clip(1))+.15*wh
    xy = .92*mid+.08*(P@mid)
    return boxes+(np.column_stack((xy-.5*widths,xy+.5*widths))-boxes).clip(-1.8,1.8)
