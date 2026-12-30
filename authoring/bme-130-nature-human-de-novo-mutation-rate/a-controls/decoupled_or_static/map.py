def infer(panel, evidence):
    p = panel
    like, cond = evidence
    # Decoupled SNP-only smoother, followed by local per-trio assignment.
    t,n = p.valid.shape
    bit = np.arange(2)
    err = p.error+p.flip[:,None,:]*(1-2*p.error)
    obs = np.where(p.marker[...,None]<0,1.,
        np.where(p.marker[...,None]==bit,1-err[...,None],err[...,None]))
    diff = bit[:,None]!=bit
    r = p.switch[:,None,:,None,None]
    tr = np.where(diff,r,1-r)
    def norm(a):
        return a/a.sum(-1,keepdims=True)
    f = np.empty_like(obs)
    f[0] = norm(obs[0])
    for i in range(1,t):
        f[i] = norm(obs[i]*(tr[i]*f[i-1,...,None,:]).sum(-1))
    interval = np.zeros_like(err)
    for i in reversed(range(1,t)):
        pair = tr[i]*f[i-1,...,None,:]
        pair = norm(pair)*f[i,...,None]
        f[i-1] = pair.sum(-2)
        interval[i] = pair[...,0,1]+pair[...,1,0]
    h = f[...,1]
    lower = h*p.orient[:,None,:]+(1-h)*(1-p.orient[:,None,:])
    a,b = lower.transpose(2,0,1)
    pair = np.stack((a*b,a*(1-b),(1-a)*b,(1-a)*(1-b)),axis=-1)
    bias = np.column_stack([p.slip/2,1-p.slip,p.slip/2])
    weight = pair[...,None]*bias[:,None,None,:]*like
    event = norm((weight[...,None]*cond).sum((2,3)))
    event[~p.valid] = np.eye(13)[0]
    return tuple(x.clip(0,1) for x in (h,interval,event))
