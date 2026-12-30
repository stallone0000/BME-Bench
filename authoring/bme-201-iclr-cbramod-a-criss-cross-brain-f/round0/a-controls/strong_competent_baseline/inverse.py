"""Simultaneous forward regression, block replacement and cyclic variable projection."""
import numpy as np


def estimate(response, data, sigma, active, faults, groups):
    m,k = data.shape
    a,b = np.split(response,[3*groups],axis=1)
    q = np.linalg.qr(b,mode='complete')[0][:,b.shape[1]:].T
    y = q @ data
    d = (q @ a).T.reshape(groups,3,-1).transpose(0,2,1)

    def fit(order, cycles, weight):
        chosen, bad, directions = {}, {}, {}
        def add(kind, slot):
            selected = chosen if kind else bad
            previous = selected.pop(slot,None)
            mat = [u for _,u in [*chosen.values(),*bad.values()]]
            comp = (np.linalg.qr(np.stack(mat,axis=1),mode='complete')[0][:,len(mat):].T
                    if mat else np.eye(len(y)))
            z = comp @ y
            w = z @ z.T
            if kind:
                # Select the residualized block and physical orientation giving
                # the largest simultaneous reduction in least-squares error.
                blocks = comp @ d
                h,r = np.linalg.qr(blocks)
                proj = h.transpose(0,2,1)
                cov = (proj @ w) @ h
                val,vec = np.linalg.eigh(cov)
                score = val[:,-1]
                for j,_ in selected.values():
                    score[j] = -np.inf
                i = np.argmax(score)
                v = np.linalg.solve(r[i],vec[i,:,-1])
                v /= np.linalg.norm(v)
                directions[slot] = v
                candidate = d[i] @ v
            else:
                blocks = comp @ q
                score = ((w @ blocks)*blocks).sum(0)/(blocks*blocks).sum(0)
                for j,_ in selected.values():
                    score[j] = -np.inf
                i = np.argmax(score)
                candidate = q[:,i]
            selected[slot] = i,candidate
            return previous is None or previous[0]!=i

        for kind,idx in order:
            add(kind,idx)
        for epoch in range(cycles):
            changed = False
            for kind,idx in order[::-1]:
                changed |= add(kind,idx)
            if not changed and epoch >= 4:
                break
        v = np.stack([directions[i] for i in range(active)])
        ids = [chosen[i][0] for i in range(active)]
        drops = [i for i,_ in bad.values()]
        frame = np.column_stack([b,np.eye(m)[:,drops]])
        proj = np.linalg.qr(frame,mode='complete')[0][:,frame.shape[1]:].T
        blocks = (proj @ a).T.reshape(groups,3,-1).transpose(0,2,1)[ids]
        obs = proj @ data
        for iteration in range(40):
            f = (blocks @ v[...,None])[...,0].T
            base,r = np.linalg.qr(f)
            coeff = np.linalg.solve(r,base.T @ obs)
            resid = obs - f @ coeff
            if iteration and np.linalg.norm(resid) >= last*(1-1e-10):
                break
            last = np.linalg.norm(resid)
            tangent = np.linalg.qr(v[...,None],mode='complete')[0][:,:,1:]
            grad = (blocks @ tangent).transpose(1,0,2).reshape(len(obs),-1)
            grad -= base @ (base.T @ grad)
            drive = coeff.repeat(2,axis=0)
            normal = (grad.T @ grad)*(drive @ drive.T)
            inc = np.linalg.solve(normal+weight*np.diag(normal)*np.eye(len(normal)),
                                  ((grad.T @ resid)*drive).sum(1))
            step = (tangent @ inc.reshape(-1,2,1))[...,0]
            for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                new = v + alpha*step
                new /= np.linalg.norm(new,axis=1,keepdims=True)
                trial = (blocks @ new[...,None])[...,0].T
                qtrial = np.linalg.qr(trial)[0]
                if np.linalg.norm(obs-qtrial @ (qtrial.T @ obs)) < last:
                    v = new
                    break
            else:
                break
        x = np.zeros((groups,3,k))
        f = (blocks @ v[...,None])[...,0].T
        coeff = np.linalg.lstsq(f,obs,rcond=None)[0]
        limit = 25./np.max(abs(v),axis=1,keepdims=True)
        coeff = np.clip(coeff,-limit,limit)
        x[ids] = v[:,:,None]*coeff[:,None]
        x = x.reshape(-1,k)
        h = np.linalg.lstsq(frame,data-a @ x,rcond=None)[0][:b.shape[1]]
        return np.linalg.norm(obs-f @ coeff), x,np.clip(h,-40.,40.)

    neural = [(True,i) for i in range(active)]
    artifact = [(False,i) for i in range(faults)]
    both = sorted(neural+artifact,key=lambda pair:(pair[1]+.5)/(active if pair[0] else faults))
    best = min([fit(order,10,1e-5) for order in
                (both,artifact+neural,neural+artifact)],key=lambda x:x[0])
    return best[1:]
