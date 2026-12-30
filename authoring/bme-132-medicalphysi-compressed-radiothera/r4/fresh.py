import numpy as np

names = ['drift','reversal','output_loss','edge_shift','late_squeeze','alternating']

def course(i):
    k,p=divmod(i,2)
    rng=np.random.default_rng(48923157+101*i)
    b,h,w=[(3,5,6),(4,5,5),(5,4,6),(4,6,6),(4,5,7),(5,5,6)][k]
    n=b*h*w
    F=[4,5,6,4,5,7][k]+p
    u=[2.,3.,1.8,4.,2.5,3.5][k]
    region=np.repeat(np.arange(4),[132,85,96,140])
    rng.shuffle(region)
    m=len(region)
    xyz=rng.uniform(-1,1,(m,3))*[16,14,21]
    xyz[:,0]+=np.choose(region,[0,19,-21,0])
    xyz[region==3]*=1.65
    cc=rng.lognormal(-2,.65,m)
    j,y,x=np.indices((b,h,w)).reshape(3,-1)
    angle=(j+p*.31)*np.pi/b
    proj=(xyz[:,0,None]*np.cos(angle)+xyz[:,1,None]*np.sin(angle))/13
    dist=(proj-x+(w-1)/2)**2+(xyz[:,2,None]/16-y+(h-1)/2)**2
    # Truncate the projected penumbra to the four closest beamlets per field.
    dist=dist.reshape(m,b,-1)
    near=np.argsort(dist,axis=2)[:,:,:4]
    primary=np.zeros_like(dist)
    np.put_along_axis(primary,near,1/(1+.29*np.take_along_axis(dist,near,2)),axis=2)
    primary=primary.reshape(m,n)*rng.uniform(.9,1.1,(m,n))
    primary*= (np.choose(region,[1.22,.47,.52,.35])/primary.sum(1))[:,None]
    rank=5+p
    L=rng.uniform(.35,1.65,(m,rank))
    R=rng.uniform(.35,1.65,(rank,n))
    scatter=.2*((L/L.sum(1,keepdims=True))@(R/R.mean(1,keepdims=True)))/n
    tail=scatter+rng.normal(0,.00137/np.sqrt(n),(m,n))
    A=primary+tail
    assert A.min()>0
    threshold=100*(tail.max()+1e-7)/A.max()
    windows=rng.uniform(.91,1.11,(F,b))
    if k==2: windows[0]=.725
    if k==4: windows[-1]=.64
    if k==5: windows[::2,::2]=.66
    windows[np.arange(F),np.arange(F)%b]=.595+.025*p
    c=dict(region=region,xyz=xyz,cc=cc,shape=(b,h,w),fractions=F,rx=u*F,
           cap=1.16*u,max_gy=u*F*np.array([1.11,.69,.72,.61]),
           mean_gy=u*F*np.array([.535,.575]),ab=np.array([2.+p,3.6-p]),
           hot=np.array([.48,.535]),windows=windows,rank=rank,threshold_perc=float(threshold))
    transfers=[]
    for t in range(F):
        phase=2*t/(F-1)-1
        gain=rng.uniform(.94,1.06,b)
        if k==2 and t==0: gain[:]=.82
        if k==4 and t==F-1: gain[:]=.94
        if k==5: gain+=.1*(-1.)**(t+np.arange(b))
        shift=rng.uniform(-.065,.065,(2,b))
        shift[0]+=[phase*.105,(-1)**t*.11,.03,.12*(-1)**p,.07,phase*.13][k]
        T=np.zeros((n,n))
        for dy in [0,1]:
            for dx in [0,1]:
                a,d=shift[:,j]
                yy=np.clip(y+dy*np.sign(d).astype(int),0,h-1)
                xx=np.clip(x+dx*np.sign(a).astype(int),0,w-1)
                T[(j*h+yy)*w+xx,np.arange(n)]+=gain[j]*abs(1-dx-abs(a))*abs(1-dy-abs(d))
        transfers.append(T)
    return c,A,transfers
