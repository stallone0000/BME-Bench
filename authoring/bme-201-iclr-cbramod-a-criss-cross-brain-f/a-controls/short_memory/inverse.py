"""Estimate a fixed orientation and a trial waveform for each active event."""
import numpy as np


def nullspace(nuisance):
    q = np.linalg.qr(nuisance, mode="complete")[0]
    return q[:, nuisance.shape[1]:].T


def locate(a, y, nuisance, count, corrupt):
    # Healthy noise coordinates are orthogonal to the coherent response.
    p = nullspace(nuisance)
    u = np.linalg.svd(p @ y, full_matrices=False)[0]
    noise = u[:, count+corrupt:].T @ p
    dist = np.linalg.norm(noise,axis=0)/np.linalg.norm(p,axis=0)
    dropped = dist.argsort()[:corrupt]
    design = np.column_stack([nuisance,np.eye(len(y))[:,dropped]])
    p = nullspace(design)
    u = np.linalg.svd(p @ y, full_matrices=False)[0]
    noise = u[:, count:].T
    d = (p @ a).T.reshape(-1,3,len(p)).transpose(0,2,1)
    q,r = np.linalg.qr(d)
    _, v, vt = np.linalg.svd(noise @ q, full_matrices=False)
    ids = v[:,-1].argsort()[:count]
    unit = np.linalg.solve(r,vt[:,-1,:,None])[...,0]
    unit /= np.linalg.norm(unit,axis=1,keepdims=True)
    # Closely spaced sources can be indistinguishable in noise-space distance.
    # Test replacements by the unexplained power over the whole recording.
    atoms = np.einsum("imj,ij->mi",d,unit)
    obs = p @ y
    for sweep in range(4):
        changed = False
        for i in reversed(range(count)):
            others = np.delete(ids,i)
            q = np.linalg.qr(atoms[:,others])[0]
            test = atoms - q @ (q.T @ atoms)
            gain = np.sum((test.T @ obs)**2,axis=1)/np.maximum(np.sum(test**2,axis=0),1e-30)
            gain[others] = -1.
            winner = np.argmax(gain)
            if gain[winner] > gain[ids[i]] * 1.00001:
                ids[i] = winner
                changed = True
        if not changed:
            break
    return p, d[ids], ids, unit[ids], design


class Tracker:
    """Fit the shared replay bank and all histories up to the current trigger."""
    def __init__(self, a, y, groups, active, faults):
        self.S = active
        self.H = a.shape[1]-3*groups
        self.G = groups
        self.frames = []
        _, _, self.ids, self.d, design = locate(a[:,:3*groups],y,a[:,3*groups:],active,faults)
        self.initial = np.flatnonzero(design[:,self.H:].any(axis=1))
        self.cols = np.r_[(3*self.ids[:,None]+np.arange(3)).ravel(),np.arange(3*groups,a.shape[1])]

    def append(self, response, y, gradient, fields, frame, faults):
        g = gradient.numpy()
        b = np.concatenate([fields.numpy()[self.cols],frame.tail.numpy()]).astype(float)
        tail = g.reshape(len(y),-1) @ b[-self.H:].reshape(self.H,-1).T
        base = np.column_stack([response[:,self.cols],tail])
        # Per-electrode covariance with the re-referenced embedding gradient.
        centered = g-g.mean(axis=1,keepdims=True)
        ch = centered.transpose(1,0,2,3).reshape(g.shape[1],len(y),-1)
        by_lead = ch @ b.transpose(1,0,2,3).reshape(g.shape[1],len(b),-1).transpose(0,2,1)
        gain = np.tensordot(frame.modes.numpy().T,by_lead,axes=1)
        item = dict(base=base,gain=gain,theta=np.zeros(len(gain)),data=y,
                    stim=frame.stimulus.numpy()[self.ids],rho=frame.decay,
                    cov=frame.covariance.numpy())
        self.frames.append(item)
        if not frame.index:
            self.select(self.initial)
        else:
            # Fit through the new contact shift before classifying line faults.
            self.select([],weighted=False)
            for _ in range(2):
                self.fit(5)
                residual = item['data'] - self.new_design @ self.coeff
                leverage = np.sum(self.new_design*(self.new_design @ self.normal),axis=1)
                score = np.linalg.norm(residual,axis=1)/np.sqrt(1+leverage)
                score[item['keep']] *= np.sqrt((1+leverage[item['keep']])/np.maximum(
                    1e-5,1-leverage[item['keep']]))
                self.select(np.argsort(score)[-faults:],weighted=False)
            self.select(np.flatnonzero(~item['keep']))
        self.fit(10)
        x = np.zeros((self.G,3,y.shape[1]))
        x[self.ids] = self.d[:,:,None]*(item['stim'][:,None]*self.coeff[:self.S])[:,None]
        return x.reshape(-1,y.shape[1]),self.coeff[-self.H:].copy()

    def select(self, bad, weighted=True):
        p = self.frames[-1]
        keep = np.ones(len(p['data']),bool)
        keep[bad] = False
        p['keep'] = keep
        white = np.eye(keep.sum())
        if weighted:
            white = np.linalg.inv(np.linalg.cholesky(p['cov'][np.ix_(keep,keep)]))
        p['white'] = white
        p['y'] = white @ p['data'][keep]

    def fit(self, iters):
        S,H = self.S,self.H
        n = S+H*len(self.frames)
        obs = np.vstack([p['y'] for p in self.frames])
        count = 2*S+sum(len(p['theta']) for p in self.frames)
        for it in range(iters):
            tangent = np.linalg.qr(self.d[...,None],mode='complete')[0][:,:,1:]
            deriv = np.zeros((count,len(obs),n))
            mem = np.zeros((H,n))
            designs = []
            row,pos = 0,2*S
            for e,p in enumerate(self.frames):
                a = p['base'] + np.einsum('i,ijk->jk',p['theta'],p['gain'])
                load = np.zeros((3*S+2*H,n))
                ids = np.arange(S)
                load[:3*S].reshape(S,3,n)[ids,:,ids] = self.d*p['stim'][:,None]
                load[3*S:3*S+H,S+e*H:S+(e+1)*H] = np.eye(H)
                # Two previous triggers in the finite impulse approximation.
                if e>2:
                    mem[:,S:S+(e-2)*H] = 0
                load[-H:] = mem
                mem = p['rho']*mem+load[3*S:3*S+H]
                good,white = p['keep'],p['white']
                b = white @ a[good]
                designs.append(b @ load)
                window = slice(row,row+len(b))
                b3 = b[:,:3*S].reshape(len(b),S,3)
                columns = np.einsum('msj,sjk->skm',b3,tangent)*p['stim'][:,None,None]
                deriv[np.arange(2*S),window,ids.repeat(2)] = columns.reshape(2*S,-1)
                k = len(p['theta'])
                deriv[pos:pos+k,window] = (white @ p['gain'][:,good]) @ load
                row += len(b)
                pos += k
            design = np.vstack(designs)
            q,r = np.linalg.qr(design)
            inv = np.linalg.inv(r)
            coeff = inv @ (q.T @ obs)
            if it==iters-1:
                break
            # Schur complement after eliminating all trial coefficients.
            resid = obs-design @ coeff
            deriv -= q @ (q.T @ deriv)
            flat = deriv.reshape(count,-1)
            rhs = flat @ (resid @ coeff.T).ravel()
            hess = flat @ (deriv @ (coeff @ coeff.T)).reshape(count,-1).T
            step = np.linalg.solve(hess,rhs)
            if np.max(abs(step))<2e-10:
                break
            self.d += (tangent @ step[:2*S].reshape(S,2,1))[:,:,0]
            self.d /= np.linalg.norm(self.d,axis=1,keepdims=True)
            pos = 2*S
            for p in self.frames:
                k = len(p['theta'])
                p['theta'] += step[pos:pos+k]
                pos += k
        self.coeff = coeff
        self.normal = inv @ inv.T
        self.new_design = a @ load
