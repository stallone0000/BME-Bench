def encode(f,prob,prior):
    # Factor each log elliptical footprint against the detector coordinate basis.
    n=len(f)
    y,x=np.mgrid[:64,:64].reshape(2,-1)-31.5
    k=np.stack([x*x,y*y,2*x*y,x,y,x*0,y*0,x*0],-1)
    x,y,w,h,t,a=np.moveaxis(f,-1,0)
    x=x-31.5
    y=y-31.5
    c,s=np.cos(t),np.sin(t)
    i,j=1/w**2,1/h**2
    xx=c*c*i+s*s*j
    yy=s*s*i+c*c*j
    xy=c*s*(i-j)
    q=np.stack([-.5*xx,-.5*yy,-.5*xy,xx*x+xy*y,yy*y+xy*x,x*0,y*0,x*0],-1)
    mass=synthesize(f).sum((2,3)).clip(0,30)
    # Link by anatomical position, morphology and signal in a common space.
    # Projected visual observations use detector order; reports retain sentence order.
    def description(p):
        return (p-[31.5,31.5,0,0,0,0])/[1.45,1.45,.65,.4,.32,.024]
    text,image=description(prior),description(f)
    words=np.ones((n,4,8))
    visual=np.zeros((n,5,8))
    words[:,:,:6]=text
    visual[:,:4,:6]=image*.1
    visual[:,:4,6]=-.05*(image**2).sum(2)
    visual[:,4,7]=.1
    odds=np.log(prob.clip(1e-6)/(1-prob).clip(1e-6))
    words[:,:,7]=(text*image-.5*image**2).sum(2)-odds
    b=np.arange(n)[:,None]
    order=np.argsort(x,axis=1)
    visual[:,:4]=visual[b,order]
    return (q[b,order]*np.sqrt(8),np.broadcast_to(k,(n,4096,8)).copy(),
            mass[b,order],words,visual)
