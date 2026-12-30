from scipy.special import ndtr

# Local joint estimation of the edge, its eccentricity and the background.
def refine(hu, anchors, context, spacing, blur):
    H,W = hu.shape
    # Estimate additive detector bands across the full field, excluding
    # bright structures on a second pass to avoid their line shadows.
    residual = hu.astype(float)
    for axis in (0,1):
        residual -= np.median(residual,axis=axis,keepdims=True)
    background = np.abs(residual)<14
    for axis in (0,1):
        residual -= (residual*background).sum(axis,keepdims=True)/background.sum(axis,keepdims=True).clip(1)
    hu = residual
    q = anchors.astype(float)
    x,y,a,b = q.T.copy()
    a = np.clip(a/2,2,9)
    b = np.clip(b/2,2,9)
    shear = np.zeros_like(x)
    oy,ox = np.mgrid[-10:11,-10:11].reshape(2,-1)
    X = np.clip(x.astype(int)[:,None]+ox,0,W-1)
    Y = np.clip(y.astype(int)[:,None]+oy,0,H-1)
    v = hu[Y,X].astype(float)
    X,Y = X+.5,Y+.5
    dc = np.percentile(v,27,axis=1)
    amp = np.clip(np.percentile(v,94,axis=1)-dc,32,85)
    bx = np.zeros_like(x)
    by = np.zeros_like(x)
    diag = np.diag([40,40,60,60,3200,.8,.45,25,25])
    for it in range(8):
        dx,dy = X-x[:,None], Y-y[:,None]
        u,w = dx/a[:,None], dy/b[:,None]
        t = shear[:,None]
        den = 1-t*t
        gx = (u-t*w)/den
        gy = (w-t*u)/den
        r = np.sqrt(u*gx+w*gy+1e-6)
        f = (np.sqrt(a*b)/blur)[:,None]
        d = (1-r)*f
        soft = ndtr(d)
        prediction = dc[:,None]+bx[:,None]*dx+by[:,None]*dy+amp[:,None]*soft
        err = v-prediction
        edge = (amp[:,None]*.39894228)*np.exp(-.5*d*d)*f/r
        common = .5*r*(1-r)
        J = np.stack([edge*gx/a[:,None],edge*gy/b[:,None],
                      edge*(gx*u+common)/a[:,None],edge*(gy*w+common)/b[:,None],
                      edge*gx*gy,np.ones_like(v),soft,dx,dy],axis=1)
        weight = 1/(1+(err/(32 if it<3 else 28))**2)
        weight *= np.clip(1.4+d*.3,.03,1)
        # Suppress adjacent enhancing tissue that spills into the fit.
        weight[(d < -.8)&(err>18)] *= .12
        # With multiple nearby foci only the brighter response is visible.
        # Censor samples where a distinct fitted neighbor explains the edge.
        if it == 5:
            separation = np.hypot(x[:,None]-x,y[:,None]-y)
            reach = np.maximum(a,b)
            left,right = np.where((separation > 1.35*np.maximum(reach[:,None],reach))
                                  & (separation < reach[:,None]+reach+3*blur)
                                  & (amp[None,:] > 27))
            competing = np.zeros_like(v)
            if len(left):
                U = (X[left]-x[right,None])/a[right,None]
                V = (Y[left]-y[right,None])/b[right,None]
                T = shear[right,None]
                R = np.sqrt((U*U+V*V-2*T*U*V)/(1-T*T))
                np.maximum.at(competing,left,amp[right,None]*ndtr((1-R)*f[right]))
        if it >= 5:
            weight[(competing > 5) & (competing+3 > amp[:,None]*soft)] *= .02
        JW = J*weight[:,None,:]
        lhs = JW @ J.swapaxes(1,2) + diag
        rhs = (JW @ err[:,:,None])[:,:,0]
        rhs[:,4] -= 550*shear
        rhs[:,6] += .3*(55-amp)
        rhs[:,7] -= 75*bx
        rhs[:,8] -= 75*by
        delta = np.linalg.solve(lhs,rhs[...,None])[...,0]
        x += delta[:,0].clip(-1.4,1.4)
        y += delta[:,1].clip(-1.4,1.4)
        a = np.clip(a+delta[:,2].clip(-1.6,1.6),1.55,9)
        b = np.clip(b+delta[:,3].clip(-1.6,1.6),1.55,9)
        shear = (shear+delta[:,4]).clip(-.60,.60)
        dc += delta[:,5]
        amp = (amp+delta[:,6]).clip(12,95)
        bx = (bx+delta[:,7]).clip(-1.7,1.7)
        by = (by+delta[:,8]).clip(-1.7,1.7)
    rms = np.sqrt((err**2*weight).sum(1)/weight.sum(1))
    dist = np.hypot(x-q[:,0],y-q[:,1])
    score = (amp-1.3*rms-1.4*dist-4*np.abs(shear))/55
    score = np.clip(score+.04*context[:,0],0,1)
    score[(x<=a)|(x>=W-a)|(y<=b)|(y>=H-b)] = 0
    return np.column_stack((x,y,2*a,2*b,score))
