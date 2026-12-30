from scipy.optimize import least_squares

def calibrate(t,B):
    h,w=B.shape[:2]
    tile=np.s_[:,h//2-2:h//2+3,w//2-2:w//2+3]
    b=B[tile[1:]]
    var=t['noise'][:,None,None,:]**2
    nv=t['nav_noise'][:,None,None,None]**2
    ref=(nv*t['y'][tile]+var*t['nav'][:,0])/(nv+var)
    weight=1/np.sqrt(nv+nv*var/(nv+var))
    a=t['times']/t['times'][-1]
    D=np.stack([1-a,a],1)
    A=(D[:,None,None,:,None]*b[None,:,:,None,:]).reshape(4,5,5,6)
    p=np.zeros((4,t['nav'].shape[1],3))
    for s in range(1,p.shape[1]):
        obs=t['nav'][:,s]
        def cost(x):
            err=(ref*np.exp(1j*(A@x)[...,None])-obs)*weight
            return err.ravel().view(float)
        bound=np.tile([1.5,2,2],2)
        x=least_squares(cost,np.zeros(6),bounds=(-bound,bound),ftol=1e-11).x
        p[:,s]=D@x.reshape(2,3)
    return np.clip(p,[-1.5,-2,-2],[1.5,2,2])

class Receiver:
    def __init__(self,scan,basis):
        if 'motion' not in scan['shared']:
            scan['shared'].update(motion=calibrate(scan['train'],basis),B=basis)
        self.p=scan['shared']['motion'][scan['echo']]
        self.gain=np.zeros(scan['y'].shape)
    def update(self,gen,*args):
        return self.p,self.gain
