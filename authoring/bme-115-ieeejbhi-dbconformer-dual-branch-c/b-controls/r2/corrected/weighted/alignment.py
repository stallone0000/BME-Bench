import numpy as np


def EA_online(x, R, sample_num):
    """
    Parameters
    ----------
    x : numpy array
        sample of shape (num_channels, num_time_samples)
    R : numpy array
        current reference matrix (num_channels, num_channels)
    sample_num: int
        previous number of samples used to calculate R

    Returns
    ----------
    refEA : numpy array
        data of shape (num_channels, num_channels)
    """

    cov = np.cov(x)
    refEA = (R * sample_num + cov) / (sample_num + 1)
    return refEA


from scipy.optimize import minimize

grid = [(r,c) for r in range(3) for c in range(7) if (r,c)!=(0,3)]
D = np.array([np.eye(20)[i]-np.eye(20)[j] for i,(r,c) in enumerate(grid)
              for j,(s,d) in enumerate(grid) if i<j and abs(s-r)+abs(d-c)==1])
samples = np.arange(1024)
tones = 9*np.sin(np.pi*(76+2*np.arange(20)[:,None])*samples/128)*(samples%512<128)

def project(v):
    a = np.fft.rfft(v)
    a[:,:16] = a[:,161:] = 0
    return np.fft.irfft(a)

class Stream:
    def __init__(self):
        self.R = np.zeros((20,20))
        self.n = 0

    def step(self, packet):
        x,g = self.fit(**packet)
        self.R = EA_online(x,self.R,self.n)
        self.n += 1
        eig,Q = np.linalg.eigh(self.R+np.eye(20))
        return x,g,(Q/np.sqrt(eig))@Q.T@x

    def fit(self,y,valid,modes,pilot,aux,basis,sigma):
        reset = bool(np.any(pilot))
        if reset:
            self.tail = np.zeros((20,1))
            self.h = np.full(len(D),.28)
            self.d = np.full((20,1),.21)
            self.b = np.ones((20,1))
        P = pilot+tones if reset else pilot
        # Scale each unknown by the L2 norm of its approximate Jacobian column.
        A = (aux[:,None]*basis).reshape(18,-1)
        scales = np.maximum(np.linalg.norm(A,axis=1),1.)
        A = A/scales[:,None]
        def mix(h):
            return np.linalg.inv(np.eye(20)+D.T@(h[:,None]*D))
        _,L = np.linalg.qr(mix(self.h)@modes)
        C = modes@np.linalg.inv(L)
        initial = np.zeros(8192+360)
        bounds = [(None,None)]*len(initial)
        if reset:
            initial = np.r_[initial,60*self.h,90*self.d.ravel(),105*self.b.ravel()]
            bounds += [(0,60*.62)]*len(D)+[(90*.03,90*.42)]*20+[(105*.82,105*1.23)]*20
        freq = np.arange(513)/4
        precision = (1+freq/10)/(50+420*np.exp(-((freq-10)/3)**2)+140*np.exp(-((freq-22)/6)**2))
        def evaluate(params,finish=False):
            h,d,b = self.h,self.d,self.b
            if reset:
                h = params[8552:-40]/60
                d = params[-40:-20,None]/90
                b = params[-20:,None]/105
            x = C@project(params[:8192].reshape(8,-1))
            H = mix(h)
            U = H@(x+P)
            delta = np.hstack([self.tail,U[:,:-1]])-U
            V = U+d*delta+params[8192:8552].reshape(20,18)@A
            blocks = V.reshape(20,8,128)
            attenuation = 1/(1+np.mean(blocks**2,axis=2)/36)
            target = .58*(.60+.69*attenuation)
            G = np.empty((20,9))
            G[:,0] = 1 if reset else self.start
            for i in range(8):
                G[:,i+1] = .42*G[:,i]+target[:,i]
            gain = (b*G)@basis
            if finish:
                self.h,self.d,self.b = h,d,b
                self.start,self.tail = G[:,8],U[:,-1:]
                return x,gain
            err = gain*V-y
            ratio = (err/width)**2
            r = valid*err/(1+ratio)
            w = 1/(sigma**2+floor**2)
            reg = np.fft.irfft(np.fft.rfft(x)*precision)
            cost = .5*np.sum(w*valid*width**2*np.log1p(ratio))+.5*np.sum(x*reg)
            r *= w
            adj = (r*V*b)@basis.T
            for i in range(7,0,-1):
                adj[:,i] += .42*adj[:,i+1]
            grad = r*gain-(blocks*(adj[:,1:]*attenuation**2)[:,:,None]).reshape(20,-1)*(.58*.69*2/(128*36))
            u = (1-d)*grad
            u[:,:-1] += d*grad[:,1:]
            raw = H.T@u
            jac = [project(C.T@(raw+reg)).ravel(),(grad@A.T).ravel()]
            if reset:
                jac.extend([-np.sum((D@raw)*(D@U),axis=1)/60,
                            np.sum(grad*delta,axis=1)/90,np.sum(r*gain*V/b,axis=1)/105])
            return cost,np.concatenate(jac)
        for floor in (.8,.24,.07,.015):
            width = 3*np.sqrt(sigma**2+floor**2)
            result = minimize(evaluate,initial,jac=True,method='L-BFGS-B',bounds=bounds,
                              options=dict(maxiter=150,ftol=1e-10,maxcor=12))
            initial = result.x
        return evaluate(initial,True)
