from scipy.ndimage import gaussian_filter, map_coordinates


def refine(hu,anchors,context,spacing,blur):
    # Two passes of subpixel radial threshold crossings followed by
    # IRLS conic fitting. The central and peripheral HU are re-estimated.
    smooth = gaussian_filter(hu,.60)
    mid = anchors[:,:2].astype(float)
    radius = anchors[:,2:]/2
    angles = np.arange(32)*(2*np.pi/32)
    rays = np.column_stack((np.cos(angles),np.sin(angles)))
    rr = np.arange(0,11,.4)
    reg = np.diag([.65,.65,.65,.22,.22])
    for it in range(3):
        points = mid[:,None,None,:]+rays[None,:,None,:]*rr[None,None,:,None]
        sample = map_coordinates(smooth,[points[...,1]-.5,points[...,0]-.5],
                                 order=1,mode='nearest')
        inner = np.percentile(sample[:,:,:5],65,axis=(1,2))
        outer = np.percentile(sample[:,:,-6:],42,axis=(1,2))
        dif = sample-(.5*(inner+outer))[:,None,None]
        k = np.argmax(dif<0,axis=2)
        valid = k>2
        k = k.clip(1,len(rr)-1)
        low = np.take_along_axis(dif,(k-1)[...,None],axis=2)[...,0]
        high = np.take_along_axis(dif,k[...,None],axis=2)[...,0]
        R = .4*(k-1+(low/np.maximum(low-high,.01)).clip(0,1))
        x,y = (rays.T[:,None,:]*R[None])/radius.T[:,:,None]
        M = np.stack([x*x,2*x*y,y*y,x,y],axis=2)
        prior = np.array([1.,0,1.,0,0])
        sol = np.tile(prior,(len(mid),1))
        for scale in (.95,.50,.32,.23):
            residual = (M@sol[:,:,None])[...,0]-1
            weight = valid/(1+(residual/scale)**2)
            MT = M.swapaxes(1,2)*weight[:,None,:]
            sol = np.linalg.solve(MT@M+reg,(MT.sum(2)+reg@prior)[:,:,None])[...,0]
        A,B,C,D,E = sol.T
        A,C = np.maximum(A,.24),np.maximum(C,.24)
        B = B.clip(-.72*np.sqrt(A*C),.72*np.sqrt(A*C))
        det = A*C-B*B
        dx,dy = (E*B-D*C)/det/2,(D*B-E*A)/det/2
        size = np.sqrt(np.maximum(1-.5*(dx*D+dy*E),.1)/det)
        mid += (np.column_stack((dx,dy))*radius).clip(-1.7,1.7)
        radius = (radius*np.column_stack((np.sqrt(C),np.sqrt(A)))*size[:,None]).clip(1.6,9)
    quality = .65*valid.mean(1)+.35*weight.mean(1)
    score = ((inner-outer)/60*quality+.1*context[:,0]).clip(0,1)
    score[((mid-radius<.1)|(mid+radius>np.array(hu.shape[::-1])-.1)).any(1)] = 0
    return np.column_stack((mid,2*radius,score))
