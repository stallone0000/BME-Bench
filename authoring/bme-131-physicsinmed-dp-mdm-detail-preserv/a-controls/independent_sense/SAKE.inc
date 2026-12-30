def fit(t,B):
    h,w,c=t['sens'].shape
    tile=np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
    f=t['times']/t['times'][-1]
    T=np.stack([1-f,f],1)
    D=(T[:,None,:,None]*B[tile].reshape(1,25,1,3)).reshape(100,6)
    var=t['nav_noise'][:,None]**2
    frac=var/(var+t['noise']**2)
    ref=t['nav'][:,0]*(1-frac[:,None,None])+t['y'][(slice(None),)+tile]*frac[:,None,None]
    out=np.zeros((4,t['nav'].shape[1],3))
    for j in range(1,out.shape[1]):
        cross=(t['nav'][:,j]*ref.conj()).sum(-1)/var[:,:,None]
        x=np.zeros(6)
        x[::3]=np.angle(cross[[0,3]].sum((1,2)))
        H=(D.T*abs(cross.ravel()))@D
        for _ in range(8):
            x+=np.linalg.solve(H,D.T@(cross.ravel()*np.exp(-1j*(D@x))).imag)
        out[:,j]=T@np.clip(x.reshape(2,3),[-1.5,-2,-2],[1.5,2,2])
    return out

class Receiver:
    def __init__(self,v,B):
        if v['echo']==0: v['shared']['p']=fit(v['train'],B)
        self.p=v['shared']['p'][v['echo']]
        self.v=v
        self.y=v['y']*np.exp(-1j*(B*self.p[v['shot']]).sum(-1))[...,None]
        v['shared'][v['echo']]=self.y
    def update(self,gen,sigma,step,stage,correct):
        scale=self.v['noise']*4
        return self.p, (.85 if step<15 else .06)/(1+(abs(self.y-gen)/scale)**6)
