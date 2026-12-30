    def associate(self, frames, spacing, dt):
        # Optimize the closed path, conditioning on its initial candidate.
        points = [np.array([p["center"] for p,w in row]) for row in frames]
        def penalty(pair):
            p,w=pair
            return sum(np.clip(9.-c["log_score"],0,18)+3.*(not c["keep"]) for c in (p,w))
        costs = [np.array([penalty(pair) for pair in row]) for row in frames]
        transitions = [np.sum((points[t-1][:,None]-points[t][None,:])**2,axis=-1)
                       * (.020*spacing**2) for t in range(len(frames))]
        best=np.inf
        for j in range(len(frames[0])):
            E=np.full(len(frames[0]),np.inf)
            E[j]=costs[0][j]
            path=[]
            for edge,obs in zip(transitions[1:],costs[1:]):
                joint=E[:,None]+edge
                path.append(joint.argmin(axis=0))
                E=joint.min(axis=0)+obs
            E+=transitions[0][:,j]
            if E.min()<best:
                best=E.min()
                seq=[E.argmin()]
                for pred in path[::-1]:
                    seq.append(pred[seq[-1]])
                result=np.array(seq[::-1])
        return result

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
        T=len(image)
        angle=np.arange(72)*np.pi/36
        dr=.25
        grid=np.arange(0,35,dr)
        uv=np.array([np.sin(angle),np.cos(angle)])[:,:,None]*grid
        coords=[uv+c[:,None,None] for c in centers]
        profile=np.stack([map_coordinates(im.astype(float),xy,order=3,mode='nearest')
                          for im,xy in zip(image,coords)])
        hard=np.stack([map_coordinates(l,xy,order=0,mode='nearest')
                       for l,xy in zip(labels,coords)])
        coarse=gaussian_filter1d(np.stack([(hard==1).sum(-1),(hard>0).sum(-1)],1)*dr,
                                 1.45,axis=-1,mode='wrap')
        # Alternate angular shortest paths with thickness and time priors.
        # A two-lap warm start and staggered seams reduce endpoint bias.
        step=.50
        states=np.arange(3.,32.01,step)
        grad=gaussian_filter(profile,(0,1.,1./dr),order=(0,0,1),
                             mode=('wrap','wrap','nearest'))/dr
        signed=np.stack([-grad,grad],1)[...,(states/dr).astype(int)]
        delta=states-coarse[...,None]
        peaks=np.max(np.where(abs(delta)<4,signed,0.),axis=-1)
        norm=np.maximum(np.median(peaks,axis=-1),6.)[:,:,None,None]
        likelihood=signed/norm-.021*delta**2
        # Realign translations independently of radial contraction.
        basis=np.array([np.sin(angle),np.cos(angle)]).T
        offsets=np.arange(-5,6)
        near=np.clip(np.arange(len(states))[:,None]+offsets,0,len(states)-1)
        transition=.19*(states[near]-states[:,None])**2
        def trace(scores):
            val=np.zeros_like(scores[:,0])
            ptr=[]
            for k in range(144):
                table=val[:,near]-transition
                choice=table.argmax(-1)
                val=table.max(-1)+scores[:,k%72]
                if k>=72: ptr.append(near[np.arange(len(states)),choice])
            out=[]
            j=val.argmax(-1)
            for pred in ptr[::-1]:
                out.append(j)
                j=pred[np.arange(T),j]
            return np.stack(out[::-1],1)
        x=coarse.copy()
        for it in range(3):
            thick=gaussian_filter(x[:,1]-x[:,0],(.72,3.),mode='wrap')
            for m in [0,1]:
                prior=x[:,1-m]+(2*m-1)*thick
                u=likelihood[:,m].copy()
                if it:
                    u-=.063*(states-prior[...,None])**2
                    shift=(x[:,m]@basis)@basis.T/36
                    target=shift+gaussian_filter(x[:,m]-shift,(.8,1.),mode='wrap')
                    u-=.11*(states-target[...,None])**2
                if m==1 or it:
                    u-=10*np.maximum(1.75-(2*m-1)*(states-x[:,1-m,None].transpose(0,2,1)),0)**2
                idx=np.roll(trace(np.roll(u,24*it,axis=1)),-24*it,axis=1)
                def sample(i):
                    return np.take_along_axis(u,np.clip(idx+i,0,len(states)-1)[...,None],axis=-1)[...,0]
                a,b,c=sample(-1),sample(0),sample(1)
                fine=.5*(c-a)/np.maximum(2*b-c-a,1e-6)
                x[:,m]=states[idx]+step*np.clip(fine,-.5,.5)
        x=gaussian_filter1d(x,1.3,axis=-1,mode='wrap')
        x[:,0]=np.clip(x[:,0],3.5,29.)
        x[:,1]=np.clip(x[:,1],x[:,0]+1.6,32.)
        return x
