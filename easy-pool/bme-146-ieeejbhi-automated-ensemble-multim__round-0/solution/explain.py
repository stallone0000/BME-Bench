def _integral(cam, head, image, chart, parts, chart_first):
    """Integrate piecewise constant Jacobians in direction of each group."""
    n = len(chart)
    groups = np.r_[6, np.repeat(7,14), np.repeat(np.arange(8,14),2)]
    T = chart.numpy()
    if cam is None:
        row = np.arange(n)
        dt = np.ones(n)
        start = np.zeros(n)
        x = T
        b = np.zeros_like(T)
        d = T[:,:,None] * np.eye(14)[groups]
    else:
        F, o = cam.filters.numpy(), cam.offsets.numpy()
        I = image.flatten(1).numpy()
        p = I @ F.T
        roots = np.divide(-o, p, out=np.zeros_like(p), where=p!=0)
        breaks = np.sort(np.c_[np.zeros(n),roots.clip(0,1),np.ones(n)],axis=1)
        row, col = np.nonzero(np.diff(breaks)>0)
        start = breaks[row,col]
        dt = breaks[row,col+1]-start
        active = (start+dt*.5)[:,None]*p[row]+o > 0
        x = active*p[row]
        b = active*o
        region = np.tile(parts.ravel(),image.shape[1])
        projections = np.stack([I[:,region==g] @ F[:,region==g].T for g in range(6)],-1)
        d = np.zeros((*x.shape,14))
        d[:,:,:6] = projections[row]*active[:,:,None]
        if chart_first is not None:
            q = T[row]
            s = q[:,:,None]*np.eye(14)[groups]
            def combine(a,b):
                return np.concatenate((a,b) if chart_first else (b,a),axis=1)
            x = combine(q,x)
            b = combine(np.zeros_like(q),b)
            d = combine(s,d)
    W = head[0].weight.numpy()
    intercept = head[0].bias.numpy()+b@W.T
    slope = x@W.T
    # Positive duration in each affine interval, including constant gates.
    a = intercept + start[:,None]*slope
    z = a + dt[:,None]*slope
    duration = np.broadcast_to(dt[:,None],z.shape).copy()
    duration[(a<=0)&(z<=0)] = 0
    cut = (a*z)<0
    duration[cut] = np.maximum(a,z)[cut]/np.abs(slope[cut])
    contrast = np.array([-1.,1.,1.,-1.,1.,-1.])/3
    coeff = contrast@head[3].weight.numpy()
    jac = (duration*coeff)@W
    contrib = np.einsum('ij,ijk->ik',jac,d)
    out = np.zeros((n,14))
    np.add.at(out,row,contrib)
    return out


def explain(panel, weights, image, chart, regions):
    a,b,c,d,e = weights
    result = np.zeros((len(image),14))
    for w,camera,head,order in [
            (a+e/2,None,panel.chart.model,True),
            (b+e/2,panel.fixed,panel.photo.model,None),
            (c,panel.fixed,panel.early.model,True),
            (d,panel.joint.imaging_model,panel.joint.classifier,False)]:
        result += w*_integral(camera,head,image,chart,regions,order)
    # Verify completeness against the native forward adapters.
    def contrast(X,T):
        z = panel.fixed(X).hidden_states
        tab = IntegratedGradientsWrapperVision(panel.chart).custom_forward(T)
        pic = IntegratedGradientsWrapperVision(panel.photo).custom_forward(z)
        combo = IntegratedGradientsWrapperVision(panel.early).custom_forward(torch.cat((T,z),1))
        joint = IntegratedGradientsWrapperJoint(panel.joint).custom_forward(X,T)
        mix = (a+e/2)*tab+(b+e/2)*pic+c*combo+d*joint
        return mix.numpy() @ (np.array([-1.,1.,1.,-1.,1.,-1.])/3)

    delta = contrast(image,chart)-contrast(image*0,chart*0)
    if np.max(np.abs(result.sum(1)-delta)) > 1e-8:
        raise ArithmeticError("integrated evidence lost")
    return result
