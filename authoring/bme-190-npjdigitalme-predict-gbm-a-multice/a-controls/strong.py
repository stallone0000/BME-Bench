def optimize(pre,post,h,prior,follow):
    """Multiscale cubic-spline FFD with robust loss, bending and receive gains."""
    import torch as t
    import torch.nn.functional as F
    from scipy.optimize import minimize
    from scipy.interpolate import BSpline
    from scipy.ndimage import map_coordinates
    t.set_num_threads(1)
    tensor = lambda x: t.as_tensor(x if x.flags.writeable else x.copy(),dtype=t.float32)
    shape = pre.shape[1:]
    index = np.indices(shape).transpose(1,2,3,0)
    fixed = tensor(post)
    from scipy.ndimage import zoom
    moving = tensor(np.stack([zoom(im,(np.array(shape)*2-1)/np.array(shape),order=3) for im in pre])).unsqueeze(0)
    mask = tensor((follow==0)&(post[0]>0))
    normal = tensor(2/(h*(np.array(shape)-1)))
    grid = tensor(index*h+prior)*normal-1
    controls = None
    for step,scale,reg,iters in [(23,.10,.00010,32),(14,.027,.00013,42),(10,.021,.00014,48)]:
        axes=[]
        for n,s in zip(shape,h):
            nseg = round((n-1)*s/step)
            coords = np.linspace(0,nseg,n)
            axes.append(tensor(BSpline.design_matrix(coords,np.arange(-3,nseg+4),3).toarray()))
        size = [a.shape[1] for a in axes]
        if controls is None:
            x = t.zeros((5,*size))
        else:
            # Evaluate old spline on new padded control lattice.
            x = controls
            for i,(old,new) in enumerate(zip(controls.shape[1:],size),1):
                coord = np.linspace(-1,new-2,new)*(old-3)/(new-3)+1
                op = tensor(np.maximum(1-np.abs(coord[:,None]-np.arange(old)),0))
                op[:,0] += tensor(np.maximum(0,-coord))
                op[:,-1] += tensor(np.maximum(0,coord-old+1))
                x = (x.movedim(i,-1)@op.T).movedim(-1,i)
        def func(z):
            c = tensor(z.reshape(x.shape)).requires_grad_(True)
            u = c
            for i,m in enumerate(axes,1):
                u = (u.movedim(i,-1)@m.T).movedim(-1,i)
            q = grid + u[:3].movedim(0,-1)*normal
            pred = F.grid_sample(moving,q.flip(-1).unsqueeze(0),align_corners=True,padding_mode='border')[0]
            diff = (pred*(1+.04*u[3:])-fixed)/scale
            loss = (((1+diff.square()).sqrt()-1)*mask).sum()*scale**2
            for i in range(1,4):
                loss = loss + reg*c.diff(n=2,dim=i).square().sum()
                loss = loss + .001*c[3:].diff(dim=i).square().sum()
            loss.backward()
            return loss.item(), c.grad.numpy().ravel().astype(float)
        ans=minimize(func,x.numpy().ravel().astype(float),method='L-BFGS-B',jac=True,
                     options={'maxiter':iters,'maxcor':8,'ftol':1.e-8})
        controls=tensor(ans.x.reshape(x.shape))
    u=controls[:3]
    for i,m in enumerate(axes,1):
        u=(u.movedim(i,-1)@m.T).movedim(-1,i)
    g=prior+u.movedim(0,-1).numpy()
    f=-g
    for _ in range(10):
        q=np.moveaxis(index+f/h,-1,0)
        f=-np.stack([map_coordinates(a,q,mode='nearest',order=1) for a in np.moveaxis(g,-1,0)],-1)
    return f,g
