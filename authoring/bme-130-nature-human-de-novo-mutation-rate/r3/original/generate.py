from types import SimpleNamespace
import numpy as np

REGIMES = ['bounds','tracts','contrasts','bridges','reversals','clones','dropout','offspring']


def chromosome(scope, index):
    r = np.random.default_rng([391720,scope,index])
    R, I, U = r.random, r.integers, r.uniform
    regime = index % 8
    t = [2,3,144,56,72,84,96,112][index//8%8] if regime==0 else int(I(47,82))
    n = 5 if index == 8 else 2 if regime == 0 else 4 if index % 16 == 5 else 3
    s, h, c = (t,2), (t,n,2), (t,n)
    rows, child = np.arange(t), np.arange(n)
    burst = (rows%27<8)[:,None]
    p = SimpleNamespace(pos=I(1,250000,t).cumsum())
    def miss(x,prob):
        return np.where(R(x.shape)<prob,-1,x.astype(int))
    p.switch = U(.004,.027,s) + burst*(.055 if regime==2 else .012)
    p.flip = U(.001,.012,s)+burst*(.06 if regime==4 or scope==1 else .008)
    p.switch[0]=0
    p.flip[0]=U(.05,.5,2)
    if index==0:
        p.flip[:]=0
        p.switch[1]=[1,0]
    x = (R(h)<p.switch[:,None]).astype(int)
    p.peer=(child[None,:,None]+I(1,n,h))%n
    p.contrast=miss(x ^ np.take_along_axis(x,p.peer,1) ^ (R(h)<.024),.12 if regime==2 else .41)
    p.contrast[0]=-1
    x[0]=I(0,2,(n,2))
    d=np.bitwise_xor.accumulate(x,axis=0)
    p.focus=np.full(t,-1)
    p.start=np.zeros(t)
    p.extend=U(.22,.85,t)
    p.paternal=U(.1,.9,t)
    i=0 if regime in (0,1) else int(I(0,5))
    while i<t-1:
        end=min(i+int(I(3,10)),t)
        j=int(I(n))
        p.focus[i:end]=j
        p.start[i:end-1]=U(.07,.26,end-i-1)
        if index==0: p.start[0]=1
        onset=np.flatnonzero(R(end-i)<p.start[i:end])
        if onset.size:
            a=i+onset[0]
            b=a+2
            while b<end and R()<p.extend[b]: b+=1
            d[a:b,j,int(R()>=p.paternal[a])]^=1
        i=end+int(I(1,4 if scope==0 or regime==1 else 10))
    f=np.bitwise_xor.accumulate((R(s)<p.flip).astype(int),axis=0)
    local=d^f[:,None]
    p.phase=I(0,2,s)
    p.anchor=miss(f^(R(s)<.045),.79 if regime==3 else .56)
    p.bridge=np.full(s,-1)
    p.parity=p.bridge.copy()
    for side in range(2):
        a=0
        while a<t-1:
            b=min(t-1,a+int(I(1,12 if regime==3 else 6)))
            p.bridge[b,side]=a
            p.parity[b,side]=f[a,side]^f[b,side]^int(R()<.012)
            a=b+int(R()<.18)
    p.error=U(.007,.034,h)+burst[:,None]*.024
    p.alt=miss((local==p.phase[:,None])^(R(h)<p.error),.09+burst[:,None]*.18)
    p.unit=I(1,11,t)
    u=p.unit[:,None]
    base=I(9,32,(t,2,2))
    near=R(t)<(.53 if regime==5 else .25)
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
    p.mosaic=U(.04,.36,t)* (1.55 if scope==2 or regime==5 else 1)
    p.allele=U(.05,.95,t)
    p.fraction=U(.3,.91,t)
    p.recur=U(.05,.62 if regime==7 else .24,t)
    carrier=listed[rows[:,None],child,((p.candidate-1)//6)[:,None]]==(R(t)>=p.allele)[:,None]
    clone=carrier & (R(t)<p.mosaic)[:,None] & (R(c)<p.fraction[:,None])
    step=r.choice(np.arange(1,7),c,p=[.06,.14,.30,.30,.14,.06])
    e=np.where(clone,p.candidate[:,None],(R(c)<p.risk[:,None])*(step+6*(R(c)>=p.father[:,None])))
    shift=np.array([-4,-2,-1,1,2,4])[(e-1)%6][:,:,None]*(((e-1)//6)[:,:,None]==np.arange(2))
    truth=lengths+shift
    p.depth=I(9,44,(t,n+2))
    if index==0: p.depth[0]=9
    p.valid=(p.depth[:,:2].min(1)>=10)[:,None] & (p.depth[:,2:]>=10)
    p.decay=U(.014,.083,h)
    p.decay[:,:,1]*=.55
    p.dropout=U(.01,.09,h)
    if regime==6 or scope==3:
        p.dropout[burst[:,0]]*=3
        p.decay[burst[:,0]]*=2
    p.slip=U(.01,.14,t)
    if index==0:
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
    calls[:,:,1]*=(R(c)<(.39 if scope==3 else .60))[:,:,None]
    p.calls=calls*u[:,:,None,None]
    primary=calls[:,:,0]
    dist=abs(primary[:,:,:,None]-base.reshape(t,1,1,4)).min(-1)
    target=primary[rows[:,None],child,dist.argmax(-1)]
    p.probe=target*u
    p.reads=I(0,21,c)
    p.support=r.binomial(p.reads,.025+.875*(truth==target[:,:,None]).mean(-1))
    p.tracked=r.choice(n,2,replace=False)
    p.relay=U(.002,.07 if regime==7 else .025,s)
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
    p.desc[:,p.tracked]=noise(truth[ix]+second,.04)*u*(R(s)<(.93 if regime==7 else .72))
    return p,1-d,e
