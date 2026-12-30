
def norm(x):
    return x/x.sum(-1,keepdims=True)

def smooth(p,k):
    # Canonical membership, phase, phase at last bridge start
    t,n=p.valid.shape
    g,f,b=np.indices((2,2,2)).reshape(3,-1)
    local=g^f
    marker=p.marker[:,:,k,None]
    q=p.error[:,:,k,None]
    obs=np.where(marker<0,1,np.where(marker==local,1-q,q))
    anchor=p.anchor[:,k,None]
    obs*=np.where(anchor<0,1,np.where(anchor==f,.955,.045))[:,None]
    reset=np.zeros(t,bool)
    ends=np.where(p.bridge[:,k]>=0)[0]
    reset[p.bridge[ends,k]]=True
    def trans(bit,prob):
        return np.where(bit[:,None]==bit,1-prob,prob)
    diff=g[:,None]!=g
    w=trans(g,p.switch[:,k,None,None])*trans(f,p.flip[:,k,None,None])
    w*=np.where(reset[:,None,None],b==f,b[:,None]==b)
    w[ends]*=np.where((b[:,None]^f)==p.parity[ends,k,None,None],.988,.012)
    fw=np.empty_like(obs)
    fw[0]=norm(obs[0]*(b==f)*np.where(f,p.flip[0,k],1-p.flip[0,k]))
    for i in range(1,t):
        fw[i]=norm((fw[i-1]@w[i])*obs[i])
    bw=np.ones_like(obs)
    change=np.zeros((t,n))
    for i in range(t-1,0,-1):
        right=bw[i]*obs[i]
        denom=right@w[i].T
        change[i]=(fw[i-1]*(right@(w[i]*diff).T)).sum(-1)/(fw[i-1]*denom).sum(-1)
        bw[i-1]=norm(denom)
    posterior=norm(fw*bw)
    return posterior@g,change,posterior@local

def infer(p,evidence):
    o,d,l=[np.stack(x,-1) for x in zip(smooth(p,0),smooth(p,1))]
    r=p.orient[:,None]
    first=l*r+(1-l)*(1-r)
    m,n=first.transpose(2,0,1)
    pairs=np.stack([m*n,m*(1-n),(1-m)*n,(1-m)*(1-n)],-1)
    event=norm((pairs[...,None]*evidence).sum(2))
    event[~p.valid]=np.eye(13)[0]
    return o.clip(0,1),d.clip(0,1),event
