"""Online joint receiver for the two synchronized links."""
import numpy as np


def templates(a, p):
    # Current aperture applied to both sides of the memory element.
    K, C, L = a['atlas'].shape
    q = a['index'][p] - a['delay'][..., None]
    z = np.zeros((*q.shape[:2], K, C, q.shape[-1]))
    for h in (0, 1):
        u = q+h
        samples = a['atlas'][:, np.arange(C)[:, None], u.clip(0,L-1)]
        z += np.moveaxis(samples, 0, 2)*((u>=0)&(u<L))[:, :, None]
    return (z * (.5*a['gain'][:, :, None, :, None])).reshape(*z.shape[:3], -1)


def encoder(a, paths):
    bank = paths[:, :, -1].astype(float)
    if a['target'] in a['channels']:
        c = list(a['channels']).index(a['target'])
        bank = np.where(a['gap'], bank, a['atlas'][:, c, None])
    q = a['capacity']
    charge = np.abs(np.einsum('pjn,krn->pkrj', a['gates'], bank))
    deposit = np.minimum(q-1, (charge[:, None]*a['sensitivity'][..., None, None, None]).astype(int))
    # Index by incoming residual. Each gate can release at most one pulse.
    count = (deposit.cumsum(-1)[..., None, :] + np.arange(q)[:, None]) // q
    bits = np.diff(count, axis=-1, prepend=0)
    return deposit.sum(-1), bits


def forecast(a, total, bits):
    # Suffix survival as a function of the state just before a future frame.
    P,D,H = a['hazard'].shape
    K,R,Q = bits.shape[2:5]
    safe = bits.sum(-1) < a['alarm']
    after = (total[...,None]+np.arange(Q)) % Q
    survive = np.ones((P,D,H,K,R,Q))
    pdf = []
    for _ in range(5):
        continuation = np.take_along_axis(survive, after[:,:,None], axis=-1)*safe[:,:,None]
        hazard = a['hazard'][...,None,None,None]
        reset = np.einsum('pde,pekrq->pdkrq',a['change'],continuation[:,:,0])
        value = (1-hazard)*np.roll(continuation,-1,axis=2) + hazard*reset[:,:,None]
        value = np.einsum('pij,pdhjrq->pdhirq',a['cardio'],value)
        # An origin with phase p receives its next packet in phase p+1.
        value = np.roll(value,-1,axis=0)
        pdf.append(survive-value)
        survive = value
    return np.stack(pdf+[survive],-1).clip(0,1).reshape(P,-1,6)


class Sensor:
    def __init__(self,a,p,initial):
        x = templates(a,p)
        G,D,K,N = x.shape
        S = G*D*K
        x = x.reshape(S,N)
        g,d,k = np.unravel_index(np.arange(S),(G,D,K))
        if initial:
            mean = x
        else:
            frac = a['tap'][p,d,None]
            mean = x[:,None]*frac+x*(1-frac)
            self.stay = a['cardio'][p]
            self.change = (a['cardio'][p,k[:,None],k]*a['change'][p,d[:,None],d]
                           *a['switch'][p,d,g[:,None],g])
        self.parts = []
        prob = a['burstprob'][p,d]
        for cov,pu in zip(a['cov'][p],(1-prob,prob)):
            root = np.linalg.inv(np.linalg.cholesky(cov))
            white = mean.reshape(-1,N) @ root.T
            offset = -.5*np.square(white).sum(1).reshape(mean.shape[:-1])
            with np.errstate(divide='ignore'):
                offset += np.log(pu) + np.log(root.diagonal()).sum()
            self.parts.append((root, (white@root).T.copy(), offset))

    def evidence(self,y):
        logs = []
        for root,weight,offset in self.parts:
            value = y@weight
            value -= .5*np.square(y@root.T).sum(1,keepdims=True)
            value += offset.ravel()
            logs.append(value)
        mx = np.maximum(logs[0].max(1),logs[1].max(1))
        for z in logs:
            z -= mx[:,None]
            np.exp(z,out=z)
            yield z.reshape(len(y),*offset.shape)


class Stream:
    def __init__(self,a,paths):
        G,D,C = a['gain'].shape
        H = a['hazard'].shape[-1]
        K,R = paths.shape[:2]
        Q = a['capacity']
        self.a = a
        self.dims = G,D,H,K,R,Q
        self.t = 0
        self.sensors = [Sensor(a,p,False) for p in range(4)] + [Sensor(a,0,True)]
        total,bits = encoder(a,paths)
        self.risk = forecast(a,total,bits)
        self.src = ((np.arange(Q)-total[...,None])%Q + Q*np.arange(R)[:,None]).reshape(4,D,K,R*Q)
        words = np.indices((3,)*4).reshape(4,-1).T
        self.lut = np.empty((4,2,81,D,K,R*Q))
        for p in range(4):
            for u in range(2):
                self.lut[p,u] = a['link'][p,u][bits[p].reshape(1,-1,4),words[:,None]].prod(-1).reshape(81,D,K,R*Q)

    def advance(self,y,symbols):
        B = len(y)
        G,D,H,K,R,Q = self.dims
        S,M = G*D*K,R*Q
        p = self.t%4
        a = self.a
        sensor = self.sensors[p if self.t else -1]
        ids = symbols @ np.array([27,9,3,1])
        if self.t:
            hazard = a['hazard'][p,:,None,:,None]
            released = (self.state*hazard).sum(-2).reshape(B,S,M)
            carry = (self.state[...,:-1,:]*(1-hazard[...,:-1,:])).reshape(B,G*D,K,(H-1)*M)
        else:
            prior = (a['prior'][:,None,None]*a['entry'][:,None]*a['init']).ravel()
        for u,lik in enumerate(sensor.evidence(y)):
            if self.t:
                step = np.empty((B,G,D,K,H,M))
                stay = np.diagonal(lik.reshape(B,G*D,K,G*D,K),axis1=1,axis2=3).transpose(0,3,1,2)
                if H>1:
                    step[...,1:,:] = ((stay*sensor.stay).swapaxes(-1,-2) @ carry).reshape(B,G,D,K,H-1,M)
                lik *= sensor.change
                step[...,0,:] = (lik.transpose(0,2,1) @ released).reshape(B,G,D,K,M)
            else:
                step = np.zeros((B,G,D,K,H,M))
                step[...,0,::Q] = (lik*prior).reshape(B,G,D,K,1)*a['style']
            step *= self.lut[p,u,ids][:,None,:,:,None,:]
            if u == 0:
                result = step
            else:
                result += step
        # Rotate the residual coordinate without mixing probe identities.
        return np.take_along_axis(result,self.src[p][None,None,:,:,None,:],axis=-1)

    def update(self,y,symbols):
        G,D,H,K,R,Q = self.dims
        state = self.advance(y,symbols)
        state /= state.sum((1,2,3,4,5),keepdims=True)
        self.state = state
        joint = state.sum(1).transpose(0,1,3,2,4)
        mass = joint.sum((1,2)).reshape(len(y),K,R,Q)
        risk = joint.reshape(len(y),-1) @ self.risk[self.t%4]
        self.t += 1
        return mass.clip(0,1),risk.clip(0,1)
