    def associate(self, frames, spacing, dt):
        from itertools import product
        t=len(self.depth)
        # A state makes all three simultaneous assignments. Both the loading
        # and the closing transition are conditional on the initial state.
        states=[]
        locations=[]
        costs=[]
        for k in range(t):
            rows=frames[k::t]
            state=np.array(list(product(*(range(len(row)) for row in rows))))
            obs=[[row[j] for row,j in zip(rows,s)] for s in state]
            xy=np.array([[p["center"] for p,w in pairs] for pairs in obs])
            loss=np.array([sum(min(18.,max(0.,9.-c["log_score"]))+
                                3.*(not c["keep"]) for pair in pairs for c in pair)
                           for pairs in obs])
            states.append(state)
            locations.append(xy)
            costs.append(loss+.018*spacing**2*np.sum(np.diff(xy,axis=1)**2,axis=(1,2)))
        transitions=[np.sum((locations[k-1][:,None]-locations[k][None,:])**2,axis=(2,3))
                     * (.020*spacing**2) for k in range(t)]
        E=np.full((len(states[0]),len(states[0])),np.inf)
        np.fill_diagonal(E,costs[0])
        path=[]
        for edge,obs in zip(transitions[1:],costs[1:]):
            joint=E[:,:,None]+edge
            path.append(joint.argmin(axis=1))
            E=joint.min(axis=1)+obs
        E+=transitions[0].T
        first,last=np.unravel_index(E.argmin(),E.shape)
        seq=[last]
        for pred in path[::-1]:
            seq.append(pred[first,seq[-1]])
        return np.stack([row[j] for row,j in zip(states,seq[::-1])],1).ravel()

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        from scipy.ndimage import map_coordinates, gaussian_filter as blur
        from scipy.special import ndtr

        n,h,w=image.shape
        t=n//3
        # Undo calibrated partial volume between slices before localizing edges.
        frames=np.einsum('tij,jthw->ithw',np.linalg.inv(self.mixing),
                         image.reshape(3,t,h,w)).reshape(n,h,w)
        angle=np.arange(72)*np.pi/36
        basis=np.stack([np.sin(angle),np.cos(angle)],1)
        dr=.25
        grid=np.arange(0,36,dr)
        uv=basis.T[:,:,None]*grid
        def polar(images, origins, order):
            return np.stack([map_coordinates(im,c[:,None,None]+uv,order=order,mode='nearest')
                             for im,c in zip(images,origins)])
        hard=polar(labels,centers,0)
        coarse=blur(np.stack([(hard==1).sum(-1),(hard>0).sum(-1)],1)*dr,
                    (0,0,1.4),mode='wrap')
        freq=np.abs(np.fft.fftfreq(t)*t)[:,None]
        k=np.arange(37)
        def regularize(x,early):
            # Separate common motion, wall thickening and through-slab bending.
            f=np.fft.rfft2(x.reshape(3,t,2,72),axes=(1,3))
            mid=(f[:,:,0]+f[:,:,1])*.5
            band=(f[:,:,1]-f[:,:,0])*.5
            def shrink(a,ka,kt,translation):
                time=(freq/kt)**8
                spec=(k/ka)**10+time*(1+(k/3)**4)
                spec[:,0]=(freq[:,0]/3.28)**9
                if translation:
                    spec[:,1]*=.0001
                curv=(a[0]-2*a[1]+a[2])/6
                linear=a-np.array([1,-2,1])[:,None,None]*curv
                cost=1.5*(freq/1.45)**4+(k/1.55)**4
                if translation:
                    cost[:,1]=0
                trend=(a[2]-a[0])*.5
                damp=(k/5.1)**8+.28*(freq/1.9)**6*(1+(k/3)**4)
                if translation:
                    damp[:,1]=0
                scale=1 if early else .42
                return (linear/(1+scale*spec)
                        -np.array([-1,0,1])[:,None,None]*trend*(
                            1/(1+scale*spec)-1/(1+scale*(spec+damp)))
                        +(a-linear)/(1+scale*spec+cost))
            mid=shrink(mid,5.9,2.7,True)
            band=shrink(band,4.35,2.5,False)
            return np.fft.irfft2(np.stack([mid-band,mid+band],2),axes=(1,3)).reshape(n,2,72)

        profile=polar(frames,centers,3)
        x=regularize(coarse,True)
        for sigma,span in [(1.24,6),(.83,3)]:
            grad=blur(profile,(0,1.,sigma/dr),order=(0,0,1),mode=('wrap','wrap','nearest'))/dr
            grad=np.stack([-grad,grad],1)
            amp=np.maximum(np.median(grad.max(-1),axis=-1,keepdims=True),8)
            offsets=np.arange(-span,span+.05,dr)
            for iteration in range(5):
                idx=np.clip(np.rint((x[...,None]+offsets)/dr).astype(int),0,len(grid)-1)
                resp=np.take_along_axis(grad,idx,-1)
                z=idx*dr
                score=resp/amp[...,None]-.004*(z-coarse[...,None])**2
                score-=(.022 if sigma>1 else .057)*(z-x[...,None])**2
                m=score.argmax(-1)
                def get(a,i=0):
                    return np.take_along_axis(a,np.clip(m+i,0,len(offsets)-1)[...,None],-1)[...,0]
                v,l,r=get(score),get(score,-1),get(score,1)
                corr=.5*(r-l)/np.maximum(2*v-l-r,1.e-6)
                jump=get(z)+dr*np.clip(corr,-.5,.5)-x
                weight=np.clip((get(resp)/amp-.26)*1.7,0,1)
                if iteration or sigma<1:
                    weight/=1+(jump/sigma)**2
                x=regularize(x+weight*jump,True)
        # Re-express measurements on nearly concentric charts.
        def transport(x,shift):
            points=x[...,None]*basis-shift[:,None,None,:]
            az=np.arctan2(points[...,0],points[...,1])
            radius=np.linalg.norm(points,axis=-1)
            return np.array([[np.interp(angle,a,r,period=2*np.pi) for a,r in zip(ai,ri)]
                             for ai,ri in zip(az,radius)])
        shift=(x.mean(axis=1)@basis)/36
        x=transport(x,shift)
        profile=polar(frames,centers+shift,3)
        def sample(base,u):
            ind=np.clip((base[...,None]+u)/dr,0,len(grid)-1.001)
            lo=ind.astype(int)
            w=ind-lo
            return (np.take_along_axis(profile,lo,-1)*(1-w)+
                    np.take_along_axis(profile,lo+1,-1)*w)

        # Robust plateau estimates on each sheet in angle and cardiac phase.
        def shade(y,width):
            def smooth(v):
                return blur(v.reshape(3,t,72),(0,.68,width),mode='wrap').reshape(n,72)
            z=smooth(y)
            for _ in range(2):
                wt=1/(1+((y-z)/16)**2)
                z=smooth(wt*y)/smooth(wt)
            return z

        u=np.arange(-2.5,2.6,.5)
        sign=np.array([-1.,1.])[None,:,None,None]
        sigma=1.11
        step=ndtr(sign*u/sigma)
        slope=-sign*np.exp(-.5*(u/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        for iteration in range(16):
            i,o=x[:,0],x[:,1]
            blood=shade(sample(i,np.arange(-7,-4,.5)).mean(-1),2.)
            muscle=shade(sample((i+o)*.5,np.array([-.45,0,.45])).mean(-1),2.4)
            outside=shade(sample(o,np.arange(3.,5.,.5)).mean(-1),1.7)
            edge=np.stack([sample(i,u),sample(o,u)],1)
            contrast=np.stack([blood-muscle,outside-muscle],1)
            res=edge-muscle[:,None,:,None]-contrast[...,None]*step
            der=contrast[...,None]*slope
            wt=1/(1+(res/17)**2)
            delta=(wt*res*der).sum(-1)/((wt*der**2).sum(-1)+130.)
            rel=np.clip((contrast-14)/35.,0,1)/(1+(delta/.86)**2)
            rel[:,0]/=1+(np.minimum(res[:,0,:,:4].mean(-1),0)/14.)**2
            rel[:,0]/=1+(np.minimum(delta[:,0],0)/.63)**2
            x=regularize(x+rel*delta,False)
        return _balance(transport(x,-shift),self.depth)


def _balance(x,depth):
    # Minimal first-order radial correction shared by both interfaces.
    a,b=x.reshape(3,-1,2,72).transpose(2,0,1,3)
    mass=(b*b-a*a).mean((0,2))*depth
    delta=(mass.mean()-mass)/(2*depth*(a+b).mean((0,2)))
    a-=delta[None,:,None]
    b+=delta[None,:,None]
    return x
