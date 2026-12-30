import numpy as np

names = ['chromatic','persistence','footprint','frame_loss','reflections','refill']
t = np.arange(300)/30
row,col = np.mgrid[-1:1:8j,-1:1:8j]
basis = np.array([np.ones_like(row),row,col,row*col,row**2,col**2])

def field(B,L,R,q,u,h,p):
    out = np.empty((300,8,8))
    v = 0.
    decay = (1-R/12)**(1/30)
    for k,load in enumerate(u):
        q = 1+(q-1)*np.exp(-1/6) if load else q*decay
        v = h[k]*v+(1-h[k])*p[k]
        out[k] = ((1-q)*B+q*L)*v-32*q
    return out,q

def run(f,n):
    rng = np.random.default_rng([387115,f,n])
    U = rng.uniform
    ref = np.zeros((8,8),bool)
    for i,j in np.ndindex(4,4):
        ref[2*i+rng.integers(2),2*j+rng.integers(2)] = True
    B = U(4.7,6.0)+U(-1.,1.,ref.shape)+.5*row
    L = B*U(.52,.81,ref.shape)
    R = U(2.8,9.7,ref.shape) if f==5 else U(4,8,ref.shape)
    q = np.zeros_like(B)
    for e,target in enumerate((B,L,R)):
        u = np.zeros(300)
        if e==1:
            u[rng.integers(42,89):]=1
        if e==2:
            u[:rng.integers(17,36)]=1
            for start in ([66,128,208] if f==5 else [104,208]):
                k = start+rng.integers(-9,10)
                u[k:k+rng.integers(18,35)]=1
        def osc(freq):
            return np.sin(2*np.pi*freq*t+U(0,6.28))
        phase = 2*np.pi*(U(1.42,1.78)*t+U(-.006,.006)*t*t)+U(0,6.28)+.22*osc(.21)
        p = (1+.08*osc(.26))*(np.sin(phase)+U(.10,.18)*np.sin(2*phase+U(-2,2))+.04*np.sin(3*phase))
        p = (p-p.mean())/p.std()
        lag = (.34 if f==1 else .14)+.085*osc(.37)
        h = (.36 if f==1 else .16)+.09*osc(.19)
        lag[0]=h[0]=0
        blur = (.075 if f==2 else .031)+.023*osc(.33)
        A,q = field(B,L,R,q,u,h,p)
        A[:,ref]=0
        s = np.array([U(.20,.36),1,U(.34,.52)])
        def plane(x):
            return x[:,None,None]
        I = np.stack([osc(U(.35,2.3))+.4*osc(U(.08,.45)) for _ in basis],1) @ basis.reshape(6,-1)
        d = plane(osc(.11))*U(-.35,.35,ref.shape)
        C = (3 if f==0 else 1.2)*plane(osc(U(.8,1.9)))*U(-1,1,ref.shape)+rng.normal(0,.45,A.shape)
        N = 9*plane(osc(U(.75,1.8)))+rng.normal(0,1,A.shape)
        D = N[...,None]+(A+I.reshape(A.shape)*1.4+d+C*U(-.65,.65,ref.shape))[...,None]*s+C[...,None]*[1,0,-1]
        for k in range(1,300):
            D[k] += lag[k]*(D[k-1]-D[k])
        J = U(.46,.88,(8,8,3))*np.exp(-D/1000)
        for _ in range(10 if f==4 else 3):
            k,i,j = rng.integers([285,8,7])
            part = J[k:k+9,i,j:j+2]
            part += .12*(U(.3,.97,3)-part)
        image = J.copy()
        for axis in (1,2):
            flux = np.diff(J,axis=axis)*plane(blur)[...,None]
            a = image.swapaxes(1,axis)
            a[:,:-1] += flux.swapaxes(1,axis)
            a[:,1:] -= flux.swapaxes(1,axis)
        assert np.allclose(image.sum((1,2)),J.sum((1,2)),rtol=1e-13)
        image += rng.normal(size=image.shape)*np.sqrt(image)*.000055
        rgb = (np.clip(np.rint(image*4095),1,4095)/4095).astype('f')
        for k in rng.choice(np.arange(12,285,12),5 if f==3 else 2,replace=False):
            rgb[k:k+(4 if f==3 else 2)] = np.nan
        yield (rgb,ref,s,lag,u,h,blur), (target,p,A)
