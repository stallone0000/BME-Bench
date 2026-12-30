
def measure(p,means,distances,best):
    def single(dist,q):
        return .01/64+.99*(dist<=2)*q**dist/(1+2*q+2*q*q)
    weight=1.
    for k in range(2):
        q=p.decay[:,:,k,None,None,None,None,None]
        a,b,c,d=single(distances[...,k,:,:],q).reshape(*best.shape[:-1],4).transpose(5,0,1,2,3,4)
        drop=p.dropout[:,:,k,None,None,None]
        like=(1-drop)*(a*d+b*c)+drop*(a*b+c*d)
        weight=weight*np.where(p.calls[:,:,k,0,None,None,None]>0,like,1)
    bias=np.stack([p.slip/2,1-p.slip,p.slip/2],1)
    weight=(weight*bias[:,None,None,None]).sum(-1)
    lengths=means[:,None]*p.unit[:,None,None,None,None]
    match=(lengths==p.probe[...,None,None,None]).mean(-1)
    prob=.025+.875*match
    weight*=prob**p.support[...,None,None]*(1-prob)**(p.reads-p.support)[...,None,None]
    desc=p.desc[...,None,None,None]
    dl=single(abs(desc-lengths)//p.unit[:,None,None,None,None],.04)
    l=p.link[...,None,None]
    weight*=np.where(desc[...,0]==0,1,l*dl[...,0]+(1-l)*dl[...,1])
    delta=np.array([.06,.14,.30,.30,.14,.06])
    prior=np.c_[1-p.risk,(p.risk*p.father)[:,None]*delta,(p.risk*(1-p.father))[:,None]*delta]
    return weight*prior[:,None,None]
