"""One small, noiseless interface check."""
import numpy as np
from worker import compute


def smoke():
    n, l, c = 12, 2, 2
    y,x = np.mgrid[-6:6,-6:6]/n
    ref = np.stack([np.ones_like(x),np.exp(2j*x)])/np.sqrt(c)
    times = np.array([.002,.006,.015,.026,.038])
    targets = np.stack(np.broadcast_arrays(np.arange(-6,6)[:,None],[0,1]),-1)
    taps = np.clip(np.arange(n)[:,None]+np.arange(-2,3),0,n-1)
    offsets = targets[taps].transpose(0,2,1,3)-targets[:,:,None]
    scan = dict(nav=np.ones((l,5,n//2,n//2),complex),times=times,te=np.array(.01),
                cov=np.eye(c,dtype=complex),pilot=np.stack([ref[:,::2,::2]]*l),
                scout=np.ones_like(x,dtype=complex),reference=ref,
                moving=np.stack([ref]*l),xy=np.stack([x,y],-1),
                offsets=offsets.astype('f'),targets=targets.astype('f'),sigma=np.array(.005))
    scan.update(delay=np.full(l,.018),dwell=np.full(l,.0002),beta=np.zeros(l,complex))
    a=scan["pilot"]
    h=n//4
    scan["pilot"]=np.concatenate((a[:,:,:h]+a[:,:,h:],a[:,:,:h]-a[:,:,h:]),axis=2)
    field,bank=compute(scan)
    print('Interface OK',field.shape,bank.shape)


if __name__=='__main__':
    smoke()
