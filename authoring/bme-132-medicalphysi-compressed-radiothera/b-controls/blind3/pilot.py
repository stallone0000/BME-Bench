import numpy as np

names = ['drift','reversal','output_loss','edge_shift','late_squeeze','alternating']

def course(i):
    k,p=divmod(i,2)
    rng=np.random.default_rng(831047+i)
    b,h,w=[(3,5,6),(4,5,5),(5,4,6),(4,6,6),(4,5,7),(5,5,6)][k]
    n=b*h*w
    F=[4,5,6,4,5,7][k]+p
    u=[2.,3.,1.8,4.,2.5,3.5][k]
    region=np.repeat(np.arange(4),[132,85,96,140])
    rng.shuffle(region)
    m=len(region)
    xyz=rng.normal(size=(m,3))*[10,9,12]
    xyz[:,0]+=np.choose(region,[0,19,-21,0])
    xyz[region==3]*=1.65
    cc=rng.lognormal(-2,.65,m)
    j,y,x=np.indices((b,h,w)).reshape(3,-1)
    angle=(j+p*.31)*np.pi/b
    proj=(xyz[:,0,None]*np.cos(angle)+xyz[:,1,None]*np.sin(angle))/13
    dist=(proj-x+(w-1)/2)**2+(xyz[:,2,None]/16-y+(h-1)/2)**2
    primary=np.where(dist<2.3,np.exp(-dist*.66),0)
    rank=5+p
    L=rng.uniform(.35,1.65,(m,rank))
    R=rng.uniform(.35,1.65,(rank,n))
    scatter=.013*(L@R)/rank
    A=primary+scatter+rng.normal(0,.00065,(m,n))
    A=np.maximum(A,0)
    scale=np.choose(region,[1.42,.63,.68,.53])*(1+.021*np.tanh(xyz[:,1]/9))
    A*= (scale/np.maximum(A.sum(1),b*2.55))[:,None]
    windows=rng.uniform(.91,1.11,(F,b))
    if k==2: windows[0]=.725
    if k==4: windows[-1]=.64
    if k==5: windows[::2,::2]=.66
    c=dict(region=region,xyz=xyz,cc=cc,shape=(b,h,w),fractions=F,rx=u*F,
           cap=1.16*u,max_gy=u*F*np.array([1.11,.61,.64,.55]),
           mean_gy=u*F*np.array([.459,.492]),ab=np.array([2.+p,3.6-p]),
           hot=np.array([.386,.436]),windows=windows,rank=rank,threshold_perc=7.)
    transfers=[]
    for t in range(F):
        phase=2*t/(F-1)-1
        gain=rng.uniform(.94,1.06,b)
        if k==2 and t==0: gain[:]=.82
        if k==4 and t==F-1: gain[:]=.94
        if k==5: gain+=.1*(-1.)**(t+np.arange(b))
        shift=rng.uniform(-.12,.12,(2,b))
        shift[0]+=[phase*.19,(-1)**t*.24,.03,.28*(-1)**p,.07,phase*.2][k]
        T=np.zeros((n,n))
        for dy in [0,1]:
            for dx in [0,1]:
                a,d=shift[:,j]
                yy=np.clip(y+dy*np.sign(d).astype(int),0,h-1)
                xx=np.clip(x+dx*np.sign(a).astype(int),0,w-1)
                T[(j*h+yy)*w+xx,np.arange(n)]+=gain[j]*abs(1-dx-abs(a))*abs(1-dy-abs(d))
        transfers.append(T)
    return c,A,transfers
