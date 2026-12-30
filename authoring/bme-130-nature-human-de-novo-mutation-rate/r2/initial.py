"""Synthetic autosomal families. All labels remain in the scoring process."""
import numpy as np
from types import SimpleNamespace

SEED = 2685419
REPS = 132
names = ['Tracts','Phase','Recurrence','Validation']
stress = ['long-donor','short-donor','phase-conflicts','sparse-anchors',
          'clonal-sharing','length-collision','stutter','relay-gaps']


def draw(c,j):
    r=np.random.default_rng([SEED,c,j])
    U,I=r.random,r.integers
    h=j%2
    T=[2,144][j] if j<2 else int(I(79,104))
    N=5 if j==1 else (4 if j%18==3 else 2 if j%9==0 else 3)
    s=(T,2)
    m=(T,N)
    a=m+(2,)
    row=np.arange(T)
    def path(prob):
        return np.bitwise_xor.accumulate((U(prob.shape)<prob).astype(int),axis=0)

    # Disjoint conversion candidate intervals with clean flanks.
    focus=np.full(T,-1)
    start=np.zeros(T)
    extend=r.uniform(.42,.81,T)
    paternal=r.uniform(.2,.8,T)
    i=int(I(1,5))
    while i<T-2:
        end=min(i+int(I(5,12 if c==0 else 9)),T-1)
        focus[i:end]=I(N)
        start[i:end-1]=r.uniform(.13,.49,end-i-1)
        i=end+int(I(2,6 if c==0 else 9))
    if c==0: extend[:]=.36 if h else .89
    inside=(focus>=0)&(np.roll(focus,1)>=0)
    pos=np.cumsum(np.where(inside,I(330,900,T),I(500000,5400000,T)))
    switch=r.uniform(.012,[.14,.15,.136,.163][c],s)
    switch[inside]*=.005
    switch[0]=0
    p=np.broadcast_to(switch[:,None],a).copy()
    p[0]=.5
    canonical=path(p)
    peer=I(1,N,a)
    peer=(peer+np.arange(N)[None,:,None])%N
    change=canonical^np.roll(canonical,1,axis=0)
    contrast=change^np.take_along_axis(change,peer,axis=1)
    contrast^=U(a)<.024
    contrast[U(a)<[.27,.22,.31,.24][c]]=-1
    contrast[0]=-1

    donor=canonical.copy()
    side=None
    for t,k in enumerate(focus):
        if k<0:
            side=None
        elif side is None and U()<start[t]:
            side=int(U()>=paternal[t])
            donor[t,k,side]^=1
            first=t
        elif side in (0,1):
            if t==first+1 or U()<extend[t]:
                donor[t,k,side]^=1
            else:
                side=2
    flip=r.uniform(.005,.19 if c==1 and not h else .094,s)
    flip[0]=.5
    F=path(flip)
    local=donor^F[:,None]
    anchor=np.where(U(s)<(.043 if c==1 and h else .09),F^(U(s)<.045),-1)
    bridge=np.full(s,-1)
    parity=bridge.copy()
    for k in range(2):
        i=0
        while i<T-1:
            end=min(T-1,i+int(I(1,5 if c==1 and h else 10)))
            bridge[end,k]=i
            parity[end,k]=F[i,k]^F[end,k]^int(U()<.012)
            i=end+int(U()<(.05 if h else .38))
    phase=I(2,size=s)
    error=r.uniform(.028,.145,a)
    alt=(local==phase[:,None]).astype(int)^(U(a)<error)
    alt[U(a)<np.where(row%19<6,.67,.29)[:,None,None]]=-1
    unit=I(1,11,T)
    base=I(9,25,(T,1,1))
    copies=np.where(U((T,1,1))<(.79 if c==2 and h else .38),
                    base+I(0,7,(T,2,2)),I(9,32,(T,2,2)))
    copies.sort(axis=-1)
    parents=copies*unit[:,None,None]
    orient=np.where(U(s)<.5,.09,.91)
    orient[U(s)<.47]=.5
    idx=local^(U(s)>=orient)[:,None]
    truth=copies[row[:,None,None],np.arange(2),idx]

    # Low-fraction parental candidate and independent germline events.
    steps=np.array([-4,-2,-1,1,2,4])
    risk=r.uniform(.025,.155,T)
    father=r.uniform(.33,.84,T)
    new_side=(U(m)>=father[:,None]).astype(int)
    step=r.choice(6,m,p=[.06,.14,.3,.3,.14,.06])
    event=(U(m)<risk[:,None])*(1+step+6*new_side)
    candidate=1+6*(U(T)<.43)+r.choice(6,T,p=[.08,.13,.29,.29,.13,.08])
    mosaic=r.uniform(.23,.94 if c==2 else .81,T)
    fraction=r.uniform(.69 if c==2 and not h else .36,.97,T)
    allele=r.uniform(.13,.87,T)
    target=(U(T)>=allele).astype(int)
    hit=(U(T)<mosaic)[:,None]&(U(m)<fraction[:,None])
    hit&=idx[row[:,None],np.arange(N),(candidate[:,None]-1)//6]==target[:,None]
    event=np.where(hit,candidate[:,None],event)
    altered=(event[...,None]>0)&((event[...,None]-1)//6==np.arange(2))
    truth+=altered*steps[(event[...,None]-1)%6]
    depth=I(9,45,(T,N+2))
    trough=row%23<4
    depth[trough]=I(7,20,(trough.sum(),N+2))
    valid=(depth[:,:2].min(1)>=10)[:,None]&(depth[:,2:]>=10)
    slip=r.uniform(.06,.76 if c==3 and not h else .48,T)
    bias=(U(T)<slip)*r.choice([-1,1],T)
    decay=r.uniform(.025,.245 if c==3 else .19,a)
    dropout=r.uniform(.0,.32 if c==3 else .22,a)
    def noise(x,q):
        z=U(x.shape)*(1+2*q+2*q*q)
        delta=sum((z>b).astype(int) for b in (q*q,q*q+q,q*q+q+1,q*q+2*q+1))-2
        return np.where(U(x.shape)<.01,I(1,65,x.shape),x+delta)
    duplicate=np.take_along_axis(truth,I(2,size=a),axis=2)
    src=np.where((U(a)<dropout)[...,None],duplicate[...,None],truth[:,:,None,:])
    src[:,:,0]+=bias[:,None,None]
    calls=np.sort(noise(src,decay[...,None]),axis=-1)*unit[:,None,None,None]
    calls[:,:,1][U(m)<[.55,.47,.60,.57][c]]=0
    primary=calls[:,:,0]
    dist=np.abs(primary[...,None]-parents.reshape(T,1,1,4)).min(-1)
    probe=primary[row[:,None],np.arange(N),dist.argmax(-1)]
    reads=I(0,13,m)
    reads[0,0]=20
    support=r.binomial(reads,.025+.875*(truth*unit[:,None,None]==probe[...,None]).mean(-1))
    tracked=r.choice(N,2,replace=False)
    relay=r.uniform(.001,.085,s)
    relay[inside]*=.005
    relay[0]=.5
    tx=path(relay)
    relay[0]=0
    recur=r.uniform(.12,.68,T)
    transmitted=(row[:,None],tracked,tx)
    secondary=altered[transmitted]&(U(s)<recur[:,None])
    direction=np.sign(steps[(event[:,tracked]-1)%6])
    length=truth[transmitted]+secondary*direction*np.where(U(s)<.82,1,-1)
    desc=np.zeros(m,int)
    link=np.full(m,.5)
    desc[:,tracked]=noise(length,.04)*unit[:,None]
    desc[U(m)<.12]=0
    e=r.uniform(.008,.12,s)
    link[:,tracked]=np.where(tx^(U(s)<e),e,1-e)
    link[U(m)<(.88 if c==3 and h else .62)]=.5
    trace=np.where(U(s)<(.48 if c==1 else .37),donor[transmitted]^(U(s)<.037),-1)
    fields=('pos switch phase alt flip anchor bridge parity error unit parents orient risk father '
            'depth valid calls decay dropout slip probe reads support tracked relay desc link '
            'focus start extend paternal peer contrast candidate mosaic fraction allele recur trace')
    values=locals()
    return SimpleNamespace(**{k:values[k] for k in fields.split()}),1-canonical,event
