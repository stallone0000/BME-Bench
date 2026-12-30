from types import SimpleNamespace
import numpy as np

SEEDS = (834685, 3142436251, 871241)
CELLS = 32
REPS = 20


def chromosome(scope, index, batch=0):
    r = np.random.default_rng([SEEDS[batch],scope,index])
    R, I, U = r.random, r.integers, r.uniform
    dense, unstable, mosaic, dropout, relay = [(scope >> k) & 1 for k in range(5)]
    t = int(I(62,83))
    n = 2 if index < 14 else 3 if index < 19 else 4
    if index == 19:
        t, n = (3,5) if scope == 0 else (16,4)
    if index == 0:
        t = 2 if scope == 0 else 144
    boundary = scope == index == 0
    s, h, c = (t,2), (t,n,2), (t,n)
    rows, child = np.arange(t), np.arange(n)
    burst = (rows%27<8)[:,None]
    p = SimpleNamespace(pos=I(1,250000,t).cumsum())
    def miss(x,prob):
        return np.where(R(x.shape)<prob,-1,x.astype(int))
    p.switch = U(.004,.027,s) + burst*(.018 if dense else .035)
    p.flip = U(.001,.012,s)+burst*(.06 if unstable else .008)
    p.switch[0]=0
    p.flip[0]=U(.05,.5,2)
    if boundary:
        p.flip[:]=0
        p.switch[1]=[1,0]
    x = (R(h)<p.switch[:,None]).astype(int)
    p.peer=(child[None,:,None]+I(1,n,h))%n
    p.contrast=miss(x ^ np.take_along_axis(x,p.peer,1) ^ (R(h)<.024),.24 if dense else .43)
    p.contrast[0]=-1
    x[0]=I(0,2,(n,2))
    d=np.bitwise_xor.accumulate(x,axis=0)
    p.focus=np.full(t,-1)
    p.start=np.zeros(t)
    p.extend=U(.22,.85,t)
    p.paternal=U(.1,.9,t)
    i=0 if dense or boundary else int(I(0,5))
    while i<t-1:
        end=min(i+int(I(3,10)),t)
        j=int(I(n))
        p.focus[i:end]=j
        p.start[i:end-1]=U(.13,.34,end-i-1)
        if boundary: p.start[0]=1
        onset=np.flatnonzero(R(end-i)<p.start[i:end])
        if onset.size:
            a=i+onset[0]
            b=a+2
            while b<end and R()<p.extend[b]: b+=1
            d[a:b,j,int(R()>=p.paternal[a])]^=1
        i=end+int(I(1,4 if dense else 10))
    f=np.bitwise_xor.accumulate((R(s)<p.flip).astype(int),axis=0)
    local=d^f[:,None]
    p.phase=I(0,2,s)
    p.anchor=miss(f^(R(s)<.045),.71 if unstable else .56)
    p.bridge=np.full(s,-1)
    p.parity=p.bridge.copy()
    for side in range(2):
        a=0
        while a<t-1:
            b=min(t-1,a+int(I(1,12 if unstable else 6)))
            p.bridge[b,side]=a
            p.parity[b,side]=f[a,side]^f[b,side]^int(R()<.012)
            a=b+int(R()<.18)
    p.error=U(.012,.054,h)+burst[:,None]*.024
    # Outages at the two ends of each candidate window.
    edge = (p.focus>=0) & (np.r_[True,p.focus[:-1]<0] | np.r_[p.focus[1:]<0,True])
    p.alt=miss((local==p.phase[:,None])^(R(h)<p.error),.12+burst[:,None]*.21+edge[:,None,None]*.23)
    p.unit=I(1,11,t)
    u=p.unit[:,None]
    base=I(9,32,(t,2,2))
    near=R(t)<(.53 if mosaic else .25)
    base[near]=I(12,20,(near.sum(),2,2))
    base.sort(axis=-1)
    p.parents=base*u[:,:,None]
    p.orient=np.where(I(0,2,s),.94,.06)
    p.orient[R(s)<.28]=.5
    listed=local^(R(s)>=p.orient)[:,None]
    lengths=base[rows[:,None,None],np.arange(2),listed]
    p.risk=U(.055,.18,t)
    p.father=U(.25,.83,t)
    p.candidate=I(1,13,t)
    p.mosaic=U(.24,.76,t) if mosaic else U(.09,.44,t)
    p.allele=U(.05,.95,t)
    p.fraction=U(.46,.94,t)
    p.recur=U(.05,.62 if relay else .24,t)
    carrier=listed[rows[:,None],child,((p.candidate-1)//6)[:,None]]==(R(t)>=p.allele)[:,None]
    clone=carrier & (R(t)<p.mosaic)[:,None] & (R(c)<p.fraction[:,None])
    step=r.choice(np.arange(1,7),c,p=[.06,.14,.30,.30,.14,.06])
    e=np.where(clone,p.candidate[:,None],(R(c)<p.risk[:,None])*(step+6*(R(c)>=p.father[:,None])))
    shift=np.array([-4,-2,-1,1,2,4])[(e-1)%6][:,:,None]*(((e-1)//6)[:,:,None]==np.arange(2))
    truth=lengths+shift
    p.depth=I(9,44,(t,n+2))
    if boundary: p.depth[0]=9
    p.valid=(p.depth[:,:2].min(1)>=10)[:,None] & (p.depth[:,2:]>=10)
    p.decay=U(.014,.083,h)
    p.decay[:,:,1]*=.55
    p.dropout=U(.01,.09,h)
    if dropout:
        p.dropout[burst[:,0]]*=3
        p.decay[burst[:,0]]*=2
    p.slip=U(.01,.14,t)
    if boundary:
        p.decay[:]=0
        p.dropout[0]=1
        p.slip[:]=1
    def noise(v,q):
        a=R(v.shape)*(1+2*q+2*q*q)
        delta=sum((a>=z).astype(int) for z in (q*q,q*q+q,q*q+q+1,q*q+2*q+1))-2
        return np.where(R(v.shape)<.01,I(1,65,v.shape),v+delta)
    src=np.where((R(h)<p.dropout)[:,:,:,None],
                 truth[rows[:,None,None],child[:,None],I(0,2,h)][:,:,:,None],truth[:,:,None,:])
    src[:,:,0]+=((R(t)<p.slip)*r.choice([-1,1],t))[:,None,None]
    calls=np.sort(noise(src,p.decay[:,:,:,None]),axis=-1)
    calls[:,:,1]*=(R(c)<(.39 if dropout else .60))[:,:,None]
    p.calls=calls*u[:,:,None,None]
    primary=calls[:,:,0]
    dist=abs(primary[:,:,:,None]-base.reshape(t,1,1,4)).min(-1)
    target=primary[rows[:,None],child,dist.argmax(-1)]
    p.probe=target*u
    p.reads=I(0,21,c)
    p.support=r.binomial(p.reads,.025+.875*(truth==target[:,:,None]).mean(-1))
    p.tracked=r.choice(n,2,replace=False)
    p.relay=U(.002,.07 if relay else .025,s)
    p.relay[0]=0
    switches=(R(s)<p.relay).astype(int)
    switches[0]=I(0,2,2)
    side=np.bitwise_xor.accumulate(switches,axis=0)
    ix=(rows[:,None],p.tracked,side)
    p.trace=miss(d[ix]^(R(s)<.037),.27)
    err=U(.014,.13,s)
    p.link=np.full(c,.5)
    p.link[:,p.tracked]=np.where(R(s)<.52,.5,np.where(side^(R(s)<err),err,1-err))
    second=np.sign(shift[ix])*(R(s)<p.recur[:,None])*np.where(R(s)<.82,1,-1)
    p.desc=np.zeros(c,int)
    p.desc[:,p.tracked]=noise(truth[ix]+second,.04)*u*(R(s)<(.93 if relay else .72))
    return p,1-d,e
