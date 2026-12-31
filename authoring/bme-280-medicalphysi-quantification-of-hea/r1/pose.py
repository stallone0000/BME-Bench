
def pose(c):
    # Consensus initialization with short, stratified minimal subsets.
    z, a = c['plan'].shape
    x,y,h = c['anchors'].T
    u = h*(2./(3*(z-1)))-1.
    o = np.ones_like(x)
    b = np.zeros_like(x)
    M = np.stack([np.stack([o,b,-y,u,b,-u*y],-1),
                  np.stack([b,o,x,b,u,u*x],-1)],1)
    d = c['bone'][0]
    idx = np.random.default_rng(405).integers(0,8,(80,6))+np.arange(6)//2*8
    L = M[idx].reshape(len(idx),12,6)
    Lt = L.transpose(0,2,1)
    par = np.linalg.solve(Lt@L+.002*np.eye(6),Lt@d[idx].reshape(len(idx),12,1))[:,:,0]
    err = ((par@M.reshape(-1,6).T-d.ravel()).reshape(len(idx),24,2)**2).sum(-1)
    p = par[np.minimum(err,.42**2).sum(1).argmin()]
    for cutoff in [.48,.4,.38,.38]:
        r = p[2]+u*p[5]
        sn,cs = np.sin(r),np.cos(r)
        off = np.stack([(cs-1)*x-sn*y,(cs-1)*y+sn*x],-1)
        resid = d-off-p[:2]-u[:,None]*p[3:5]
        M[:,:,2] = np.stack([-sn*x-cs*y,cs*x-sn*y],-1)
        M[:,:,5] = u[:,None]*M[:,:,2]
        w = 1/(1+(np.linalg.norm(resid,axis=1)/cutoff)**6)
        mt = (M*w[:,None,None]).reshape(-1,6).T
        p += np.linalg.solve(mt@M.reshape(-1,6)+1.e-7*np.eye(6),mt@resid.ravel())
    return (p[:3]+np.linspace(-1,1,z)[:,None]*p[3:]).T[:,:,None]


def register(c, edge, ok):
    # Back-project measured endpoints. Compare with the planning polygon at
    # the displaced angle before scattering residuals onto planning vertices.
    p = c['plan']
    z,a = p.shape
    angle = np.arange(a)*2*np.pi/a
    dx,dy,yaw = pose(c)
    co,si = np.cos(angle),np.sin(angle)
    radius = p+edge[0]
    x,y = radius*co-dx,radius*si-dy
    q = (np.arctan2(y*co-x*si,x*co+y*si)-yaw)*a/(2*np.pi)
    j = np.floor(q).astype(int)
    t = q-j
    left = (np.arange(a)+j)%a + a*np.arange(z)[:,None]
    right = (np.arange(a)+j+1)%a + a*np.arange(z)[:,None]
    step = 2*np.pi/a
    base = np.sin(step)/(np.sin((1-t)*step)/p.ravel()[left]+np.sin(t*step)/p.ravel()[right])
    d = np.hypot(x,y)-base
    def scatter(v):
        l = np.bincount(left.ravel(), ((1-t)*v).ravel(),minlength=p.size)
        r = np.bincount(right.ravel(),(t*v).ravel(),minlength=p.size)
        return (l+r).reshape(edge.shape)
    weight = scatter(ok[0])
    return scatter(ok[0]*d)/weight.clip(.05),weight>.45
