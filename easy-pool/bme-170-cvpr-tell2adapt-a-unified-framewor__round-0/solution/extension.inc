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
        # The translation mode of both curves follows the noisy origin. Penalizing
        # it like a tissue velocity would make both surfaces miss the same edge.
        k=np.arange(37)
        w=np.arange(T)[:,None]
        angular=(np.sin(k*np.pi/72)/np.sin(6*np.pi/72))**4
        temporal=(np.sin(w*np.pi/T)/np.sin(2.5*np.pi/T))**4
        temporal=temporal*np.where(k==1,.002,1.)
        def smooth(z, strength=1.):
            f=np.fft.rfft2(z,axes=(0,2))
            a=f.mean(axis=1)
            b=(f[:,1]-f[:,0])*.5
            a/=1+strength*(.27*angular+.23*temporal)
            b/=1+strength*(.68*angular+.45*temporal+(.025*(k==1)))
            return np.fft.irfft2(np.stack([a-b,a+b],1),axes=(0,2))

        # Obtain signed matched responses at three scales. Normalize the edge
        # amplitude locally to avoid fitting bright fat in low-signal sectors.
        x=smooth(coarse,1.5)
        for scale,extent,rounds in [(1.34,6.,5),(.95,3.,5),(.78,2.,5)]:
            grad=gaussian_filter(profile,(0,.87,scale/dr),order=(0,0,1),
                                 mode=('wrap','wrap','nearest'))/dr
            grad=np.stack([-grad,grad],1)
            offsets=np.arange(-extent,extent+.05,dr)
            # Alternating local likelihood maximization and global cyclic
            # thin-plate updates. Re-evaluate trust and signs after every step.
            for iteration in range(rounds):
                idx=np.clip(np.rint(x/dr).astype(int)[...,None]+np.rint(offsets/dr).astype(int),
                            0,len(grid)-1)
                resp=np.take_along_axis(grad,idx,-1)
                amp=np.maximum(np.median(np.max(resp,-1),axis=-1,keepdims=True),6)
                z=idx*dr
                delta=z-x[...,None]
                bias=z-coarse[...,None]
                value=resp/amp[...,None]-.003*bias**2
                value-=delta**2*(.018 if scale>1 else .042)
                m=value.argmax(-1)
                def get(a,i=0):
                    return np.take_along_axis(a,np.clip(m+i,0,len(offsets)-1)[...,None],-1)[...,0]
                v=get(value)
                l,h=get(value,-1),get(value,1)
                corr=.5*(h-l)/np.maximum(2*v-l-h,1.e-6)
                optimum=get(z)+dr*np.clip(corr,-.5,.5)
                support=np.clip((get(resp)/amp-.12)*1.5,.05,1.)
                jump=optimum-x
                if iteration or scale<=1.:
                    support/=1+(jump/(.87*scale))**2
                x=smooth(x+support*jump,1.0 if scale>1 else .68)
        # Work in a co-moving frame, transporting the polar charts explicitly.
        basis=np.stack([np.sin(angle),np.cos(angle)],-1)
        def transport(x,shift):
            points=x[...,None]*basis-shift[:,None,None,:]
            az=np.arctan2(points[...,0],points[...,1])
            radius=np.linalg.norm(points,axis=-1)
            out=np.empty_like(x)
            for i in range(T):
                for j in range(2):
                    out[i,j]=np.interp(angle,az[i,j],radius[i,j],period=2*np.pi)
            return out
        # Isolated papillary structures can displace the inner edge by
        # several pixels. Re-initialize from a robust low-order thickness fit.
        modes=np.stack([np.ones_like(angle)]+[fun(k*angle) for k in range(1,4)
                                             for fun in [np.sin,np.cos]],1)
        width=x[:,1]-x[:,0]
        fit=width@np.linalg.pinv(modes.T)@modes.T
        for iteration in range(6):
            weights=1/(1+((width-fit)/.68)**2)
            design=weights[:,:,None]*modes
            coeff=np.linalg.solve(modes.T@design,(design.transpose(0,2,1)@width[:,:,None]))
            fit=(modes@coeff)[...,0]
        x[:,0]=x[:,1]-fit
        shift=(x.mean(axis=1)@basis)/36.
        x=transport(x,shift)
        coords=[uv+c[:,None,None] for c in centers+shift]
        profile=np.stack([map_coordinates(im.astype(float),xy,order=3,mode='nearest')
                          for im,xy in zip(image,coords)])
        from scipy.special import ndtr
        def sample(offset,base):
            ind=np.broadcast_to(np.clip((base[...,None]+offset)/dr,0,len(grid)-1),
                                (T,72,len(offset)))
            lo=ind.astype(int)
            w=ind-lo
            return (np.take_along_axis(profile,lo,-1)*(1-w)+
                    np.take_along_axis(profile,np.minimum(lo+1,len(grid)-1),-1)*w)
        # Estimate a shading field from reliable blood pool and wall samples.
        # The low harmonics for intensity need not match those for deformation.
        def lowpass(a,sig):
            return gaussian_filter(a,(.85,sig),mode='wrap')
        def shade_fit(samples,sig):
            sm=lowpass(samples,sig)
            for i in range(3):
                weights=1/(1+((samples-sm)/14)**2)
                sm=lowpass(weights*samples,sig)/lowpass(weights,sig)
            return sm
        freq=(np.minimum(w,T-w))
        def regularize(z):
            f=np.fft.rfft2(z,axes=(0,2))
            a=f.mean(axis=1)
            b=(f[:,1]-f[:,0])*.5
            a/=1+.05*(k/5)**10+.07*(freq/2)**6*np.where(k==1,.0001,1)
            b/=1+.24*(k/3.5)**8+.11*(freq/2)**6
            return np.fft.irfft2(np.stack([a-b,a+b],1),axes=(0,2))
        # Joint partial-volume likelihood. Use a nominal blur and
        # downweight tissue dropouts by their pre-edge signal and fit residual.
        u=np.arange(-3.,3.1,.5)
        for iteration in range(20):
            i,o=x[:,0],x[:,1]
            blood=shade_fit(sample(np.arange(-8,-4,.5),i).mean(-1),4)
            mid=sample(np.array([-.5,0,.5]),.5*(i+o)).mean(-1)
            wall=shade_fit(mid,2.6)
            outside=shade_fit(sample(np.arange(3.,5.,.5),o).mean(-1),1.6)
            edge=np.stack([sample(u,i),sample(u,o)],1)
            contrast=np.stack([blood-wall,outside-wall],1)
            direction=np.array([-1,1])[None,:,None,None]
            sig=1.18
            model=wall[:,None,:,None]+contrast[...,None]*ndtr(direction*u/sig)
            error=edge-model
            weights=1/(1+(error/17)**2)
            der=-direction*contrast[...,None]*np.exp(-.5*(u/sig)**2)/(sig*np.sqrt(2*np.pi))
            step=(weights*error*der).sum(-1)/((weights*der**2).sum(-1)+150.)
            rel=np.minimum(1.,np.maximum(0,contrast)/35.)
            rel[:,0]*=1/(1+(np.minimum(error[:,0,:,:5].mean(-1),0)/14.)**2)
            rel/=1+(step/.92)**2
            rel[:,0]/=1+(np.minimum(step[:,0],0.)/.60)**2
            x=regularize(x+rel*step)
        x=transport(x,-shift)
        x[:,0]=np.clip(x[:,0],4,29)
        x[:,1]=np.clip(x[:,1],x[:,0]+1.6,32)
        return x
