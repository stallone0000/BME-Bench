import numpy as np
from types import SimpleNamespace

# Two complementary stresses in each cohort. Independent per-panel streams.
names = ['Assembly','Gaps','Stutter','Overlap']
stress = ['reversals','shared-endpoints','marker-deserts','depth-troughs',
          'shared-offset','dropout','allele-collisions','relay-gaps']

def draw(c,j):
    r=np.random.default_rng([731914,c,j])
    U,I=r.random,r.integers
    h=j%2
    T=[2,144][j] if j<2 else int(I(91,119))
    N=[2,5,3,3,3,2,3,4,3,3,3,3,3,3,3,3,3,3,3,3][j%20]
    s=(T,2)
    m=(T,N)
    a=m+(2,)
    row=np.arange(T)
    trough=(row%27 < (11 if c==1 else 5))
    def path(prob):
        return np.bitwise_xor.accumulate((U(prob.shape)<prob).astype(int),axis=0)
    pos=np.cumsum(I(500,850000,T))
    switch=r.uniform(.004,[.141,.133,.116,.164][c],s)
    switch[0]=0
    flip=r.uniform(.005,[.18,.065,.04,.105][c],s)
    flip[0]=.5
    if c==0 and not h: flip[::9]=.42
    F=path(flip)
    p=np.broadcast_to(switch[:,None],a).copy()
    p[0]=.5
    canonical=path(p)
    local=canonical^F[:,None]
    anchor=np.where(U(s)<[.085,.068,.066,.091][c],F^(U(s)<.045),-1)
    bridge=np.full(s,-1)
    parity=bridge.copy()
    for k in range(2):
        i=0
        while i<T-1:
            end=min(T-1,i+int(I(1,5 if c==0 and h else 10)))
            bridge[end,k]=i
            parity[end,k]=F[i,k]^F[end,k]^int(U()<.012)
            i=end+int(U()<(.05 if h else .38))
    phase=I(2,size=s)
    error=r.uniform(.035,.165,a)
    alt=(local==phase[:,None]).astype(int)^(U(a)<error)
    missing=np.where(trough,[.49,.92 if not h else .73,.48,.65][c],
                     [.24,.30,.25,.29][c])
    alt[U(a)<missing[:,None,None]]=-1
    unit=I(1,11,T)
    base=I(9,25,(T,1,1))
    copies=np.where(U((T,1,1))<([.25,.21,.32,.78 if not h else .5][c]),
                    base+I(0,7,(T,2,2)),I(9,32,(T,2,2)))
    copies.sort(axis=-1)
    parents=copies*unit[:,None,None]
    orient=np.where(U(s)<.5,.12,.88)
    orient[U(s)<.54]=.5
    idx=local^(U(s)>=orient)[:,None]
    truth=copies[row[:,None,None],np.arange(2),idx]
    risk=r.uniform(.05,[.29,.196,.34,.306][c],T)
    father=r.uniform(.32,.86,T)
    side=(U(m)>=father[:,None]).astype(int)
    step=r.choice(6,m,p=[.06,.14,.3,.3,.14,.06])
    hit=U(m)<risk[:,None]
    event=hit*(1+step+6*side)
    truth+=((side[...,None]==np.arange(2))*(hit*np.array([-4,-2,-1,1,2,4])[step])[...,None])
    depth=I(9,45,(T,N+2))
    if c==1 and h: depth[trough]=I(7,17,(trough.sum(),N+2))
    valid=(depth[:,:2].min(1)>=10)[:,None]&(depth[:,2:]>=10)
    slip=r.uniform(.06,.74 if c==2 and not h else .42,T)
    bias=(U(T)<slip)*r.choice([-1,1],T)
    decay=r.uniform(.025,.23 if c==2 else .17,a)
    dropout=r.uniform(.0,.38 if c==2 and h else .19,a)
    def noise(x,q):
        z=U(x.shape)*(1+2*q+2*q*q)
        delta=sum((z>b).astype(int) for b in (q*q,q*q+q,q*q+q+1,q*q+2*q+1))-2
        return np.where(U(x.shape)<.01,I(1,65,x.shape),x+delta)
    duplicate=np.take_along_axis(truth,I(2,size=a),axis=2)
    src=np.where((U(a)<dropout)[...,None],duplicate[...,None],truth[:,:,None,:])
    src[:,:,0]+=bias[:,None,None]
    calls=np.sort(noise(src,decay[...,None]),axis=-1)*unit[:,None,None,None]
    calls[:,:,1][U(m)<[.50,.40,.55,.48][c]]=0
    primary=calls[:,:,0]
    dist=np.abs(primary[...,None]-parents.reshape(T,1,1,4)).min(-1)
    probe=primary[row[:,None],np.arange(N),dist.argmax(-1)]
    reads=I(0,16,m)
    reads[0,0]=20
    support=r.binomial(reads,.025+.875*(truth*unit[:,None,None]==probe[...,None]).mean(-1))
    tracked=r.choice(N,2,replace=False)
    relay=r.uniform(.001,.05,s)
    relay[0]=.5
    tx=path(relay)
    relay[0]=0
    desc=np.zeros(m,int)
    link=np.full(m,.5)
    desc[:,tracked]=noise(truth[row[:,None],tracked,tx],.04)*unit[:,None]
    desc[U(m)<.17]=0
    e=r.uniform(.008,.12,s)
    link[:,tracked]=np.where(tx^(U(s)<e),e,1-e)
    link[U(m)<(.86 if c==3 and h else .5)]=.5
    fields='pos switch phase alt flip anchor bridge parity error unit parents orient risk father depth valid calls decay dropout slip probe reads support tracked relay desc link'
    values=locals()
    return SimpleNamespace(**{k:values[k] for k in fields.split()}),1-canonical,event
