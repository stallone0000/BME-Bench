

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
    # Fit all strips together. Include the sampled peak in the derivative
    # since it changes with both onset and width.
    def pulse(u):
        u = np.maximum(u, 0.)
        base = u*u*np.exp(-u)
        return base*u, base*(3-u)

    def evaluate(x):
        start, width, gap, ratio = x.T[...,None]
        u = (time-start)/width
        v = (time-start-gap)/(1.62*width)
        first, du = pulse(u)
        second, dv = pulse(v)
        late = ratio*dv/1.62
        y = first+ratio*second
        jac = np.stack([-(du+late)/width, -(du*u+ratio*dv*v)/width,
                        -late/width, second], axis=1)
        peak = y.argmax(1)
        scale = y.max(1, keepdims=True)
        y /= scale
        slope = jac[np.arange(len(x)),:,peak]
        return y, (jac-slope[:,:,None]*y[:,None])/scale[:,None]

    x = np.tile([4.,1.3,10.,.2], (len(a),1))
    for scale in [.2,.1,.05,.025,.012,.006]+[.005]*8:
        y,J = evaluate(x)
        r = a-y
        weighted = J/np.hypot(1.,r[:,None]/scale)
        normal = weighted @ J.swapaxes(1,2) + 1e-6*np.eye(4)
        step = np.linalg.solve(normal, weighted @ r[...,None])[...,0]
        x = np.clip(x+step, [3.,.8,7.,.05], [5.,2.2,13.,.4])
    return evaluate(x)[0]
