

def recover_input(data):
    panel = data["panel"]
    # Pilot curve, then reject displaced vessels as whole curves.
    time = np.arange(panel.shape[2])*float(data['dt'])
    early = np.clip(panel[..., time <= 10.8],0,1).sum(-1)
    idx = np.argsort(-early,axis=1)[:,:12]
    center = np.median(np.take_along_axis(panel,idx[:,:,None],axis=1), axis=1)
    distance = np.minimum((panel-center[:,None])**2, .006).mean(-1)
    keep = distance <= 2.3*np.quantile(distance, .22, axis=1, keepdims=True)
    a = np.median(np.where(keep[...,None], panel, center[:,None]), axis=1)
    for _ in range(3):
        w = keep[...,None]/(1+((panel-a[:,None])/.044)**4)
        a = (w*panel).sum(1)/w.sum(1)
    # Smooth within the two-pulse acquisition family.
    from scipy.optimize import least_squares
    t = np.arange(panel.shape[-1])*data['dt']
    def model(x):
        start, width, gap, ratio = x
        def gamma(s,w):
            u = np.maximum(t-s,0)/w
            return u**3*np.exp(-u)
        y = gamma(start,width)+ratio*gamma(start+gap,1.62*width)
        return y/y.max()
    for b,y in enumerate(a):
        res = least_squares(lambda x: model(x)-y, [4.,1.3,10.,.2],
                            bounds=([3.,.7,7.,.05],[5.,2.3,13.,.4]),loss='soft_l1',f_scale=.005)
        a[b] = model(res.x)
    return a
