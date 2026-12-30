import numpy as np

# name, beam grid, fractions, rank, lateral shift, fraction Gy
REGIMES = [
    ('short', (4,5,6),2,4,.08,3.8),
    ('drift',(5,6,6),6,6,.23,2.0),
    ('reversal',(6,5,7),5,7,.31,2.6),
    ('asymmetric',(4,7,8),4,5,.19,1.6),
    ('output',(7,6,6),7,8,.14,2.3),
    ('long',(8,5,8),8,10,.26,1.9),
]

def banks(c):
    b,h,w=c['shape']
    y,s=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    P=np.kron(np.eye(b),np.stack([np.ones_like(y),np.exp(-1.8*(y*y+s*s)),s,y],-1).reshape(-1,4))
    G=[]
    for k in range(4):
        v=c['cc']*(c['region']==k)
        delta=c['xyz']-np.average(c['xyz'],0,weights=v)
        G.extend([v,*(delta.T*v)])
    G=np.array(G).T
    return P/np.linalg.norm(P,axis=0),G/np.linalg.norm(G,axis=0)

def course(i,rep):
    name,shape,F,r,amp,u=REGIMES[i]
    rng=np.random.default_rng(4269217+197*i+rep)
    b,h,w=shape
    n=b*h*w
    m=4*n+80*rep
    reg=rng.permutation(np.repeat(range(4),[m*4//10,m//5,m//5,m- (m*4//10+2*(m//5))]))
    xyz=rng.normal(size=(m,3))
    xyz/=np.maximum(1,np.linalg.norm(xyz,axis=1,keepdims=True)/2.1)
    xyz*=np.array([[11,10,12],[7,8,10],[8,6,11],[19,19,16]])[reg]
    xyz+=np.array([[0,0,0],[27,4,-3],[-8,29,6],[0,0,0]])[reg]
    if rep: xyz[:,0]*=-1
    R=F*u
    windows=rng.uniform(1.25,1.68,(F,b))
    windows[np.arange(F),np.arange(F)%b]=.91
    # End-of-course machine availability falls on two adjacent fields.
    windows[-1, (np.arange(2)+rep) % b] = .94
    c=dict(shape=shape,region=reg,xyz=xyz,cc=rng.lognormal(-2,.62,m),
           fractions=F,rx=R,cap=1.65*u,windows=windows,rank=r,threshold_perc=8.,
           max_gy=R*np.array([1.14,.76,.75,.82]),mean_gy=R*np.array([.47,.46]),
           ab=np.array([2.+rep,3.5]),hot=np.array([.49,.48]))
    # Truncated primary pencil beams plus broad scatter and small unresolved texture.
    y,x=np.indices((h,w))
    beams=[]
    for theta in (np.arange(b)+.17*rep)*2*np.pi/b:
        lateral=xyz[:,0]*np.cos(theta)+xyz[:,1]*np.sin(theta)
        dx=x.ravel()-(w-1)/2-lateral[:,None]*w/109
        dy=y.ravel()-(h-1)/2-xyz[:,2,None]*h/105
        beams.append(np.exp(-.62*(dx*dx+dy*dy)))
    core=np.hstack(beams)
    core[core<.23]=0
    scatter=(rng.uniform(.25,1,(m,r))@rng.uniform(.25,1,(r,n)))*(.074/r)
    texture=rng.standard_normal((m,n))
    P,G=banks(c)
    for bank,transpose in [(P,False),(G,True)]*3:
        if transpose: texture=texture.T
        Q=np.linalg.qr(bank)[0]
        texture-=.18*texture@Q@Q.T
        if transpose: texture=texture.T
        texture[core>0]=0
    A=core+scatter+(.0049 if i==3 else .0055)*texture
    scale=np.array([1.,.418,.401,.435])[reg]*(1+np.where(reg==0,.0135,.06)*rng.uniform(-1.73,1.73,m))
    A=np.maximum(A,.0001)
    tilt=(1-2*rep)*(.14+.018*i)
    reference=1+tilt*np.tile((y.ravel()*2/(h-1)-1),b)
    # A localized off-axis fluence boost changes with field angle.
    offset = .23 * w * np.cos(2*np.pi*np.arange(b)/b)[:,None,None]
    boost = np.exp(-((x-(w-1)/2-offset)**2 + (y-(h-1)/2)**2)/1.8)
    reference += .20 * (boost-boost.mean()).ravel()
    A*= (scale/(A@reference))[:,None]
    def transfers():
        for t in range(F):
            T=np.zeros((n,n))
            for j in range(b):
                gain=rng.uniform(.94,1.08)
                if i==4: gain=.71 if (j+t)%3==0 else 1.17
                if i==1: gain-=.09*t/(F-1)
                sx,sy=rng.uniform(-amp,amp,2)
                if i==2: sx=(-1)**(t+j)*amp
                if i==3: sy=amp
                col=j*h*w+y*w+x
                for a in [0,1]:
                    for d in [0,1]:
                        dest=j*h*w+(y+a*int(np.sign(sy))).clip(0,h-1)*w+(x+d*int(np.sign(sx))).clip(0,w-1)
                        T[dest,col]+=gain*(abs(sy) if a else 1-abs(sy))*(abs(sx) if d else 1-abs(sx))
            yield T
    return c,A,transfers()
