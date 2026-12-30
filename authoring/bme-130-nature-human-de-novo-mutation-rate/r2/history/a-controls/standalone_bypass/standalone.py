"""Standalone implementation with no edits to the installed modules."""
import numpy as np
def noise(d, q):
    prob = q**np.minimum(d, 3) / (1 + 2*q + 2*q*q)
    return .01/64 + .99*np.where(d <= 2, prob, 0.)


def measure(panel, means, distances, best):
    p = panel
    # Integrate the two possible origins of a surviving allele after dropout.
    q = p.decay[:,:,None,None,None,:,None,None]
    a = noise(distances,q)
    normal = a[...,0,0]*a[...,1,1] + a[...,1,0]*a[...,0,1]
    lost = a[...,0,0]*a[...,0,1] + a[...,1,0]*a[...,1,1]
    d = p.dropout[:,:,None,None,None,:]
    assay = (1-d)*normal + d*lost
    # For equal alleles the redundant factor two is constant across hypotheses.
    assay[:,:,:,:,:,1] = np.where((p.calls[:,:,1,0]==0)[:,:,None,None,None],
                                   1.,assay[:,:,:,:,:,1])
    read = assay.prod(-1)
    transfer = p.desc // p.unit[:,None]
    p4 = noise(abs(transfer[:,:,None,None,None] - means[:,None]), .04)
    r = p.link[:,:,None,None]
    family = np.where(transfer[:,:,None,None] == 0, 1.,
                      r*p4[...,0] + (1-r)*p4[...,1])
    steps = np.array([.06,.14,.30,.30,.14,.06])
    mu = p.risk[:,None]
    f = p.father[:,None]
    prior = np.column_stack([1-mu, mu*f*steps, mu*(1-f)*steps])
    joint = read * (family * prior[:,None,None,:])[...,None]
    # Axes are locus, child, parental pair, primary bias, event.
    joint = joint.swapaxes(-1,-2)
    likelihood = joint.sum(-1)
    return likelihood, joint / likelihood[...,None]
def infer(panel, evidence):
    p = panel
    like, cond = evidence
    # Decoupled SNP-only smoother, followed by local per-trio assignment.
    t,n = p.valid.shape
    bit = np.arange(2)
    err = p.error+p.flip[:,None,:]*(1-2*p.error)
    obs = np.where(p.marker[...,None]<0,1.,
        np.where(p.marker[...,None]==bit,1-err[...,None],err[...,None]))
    diff = bit[:,None]!=bit
    r = p.switch[:,None,:,None,None]
    tr = np.where(diff,r,1-r)
    def norm(a):
        return a/a.sum(-1,keepdims=True)
    f = np.empty_like(obs)
    f[0] = norm(obs[0])
    for i in range(1,t):
        f[i] = norm(obs[i]*(tr[i]*f[i-1,...,None,:]).sum(-1))
    interval = np.zeros_like(err)
    for i in reversed(range(1,t)):
        pair = tr[i]*f[i-1,...,None,:]
        pair = norm(pair)*f[i,...,None]
        f[i-1] = pair.sum(-2)
        interval[i] = pair[...,0,1]+pair[...,1,0]
    h = f[...,1]
    lower = h*p.orient[:,None,:]+(1-h)*(1-p.orient[:,None,:])
    a,b = lower.transpose(2,0,1)
    pair = np.stack((a*b,a*(1-b),(1-a)*b,(1-a)*(1-b)),axis=-1)
    bias = np.column_stack([p.slip/2,1-p.slip,p.slip/2])
    weight = pair[...,None]*bias[:,None,None,:]*like
    event = norm((weight[...,None]*cond).sum((2,3)))
    event[~p.valid] = np.eye(13)[0]
    return tuple(x.clip(0,1) for x in (h,interval,event))


def predict(raw):
    raw.marker = np.where(raw.alt<0,-1,raw.alt ^ raw.phase[:,None,:])
    copies = raw.parents//raw.unit[:,None,None]
    k = np.arange(4)
    m = np.stack([copies[:,0,k//2],copies[:,1,k%2]],-1)
    steps = np.zeros((13,2),int)
    steps[1:7,0] = steps[7:,1] = [-4,-2,-1,1,2,4]
    m = m[:,:,None]+steps
    u = raw.calls//raw.unit[:,None,None,None]
    bias = np.array([[-1,0],[0,0],[1,0]])
    d = abs(m[:,None,:,:,None,None,:,None]+bias[None,None,None,None,:,:,None,None]
            -u[:,:,None,None,None,:,None,:])
    return infer(raw,measure(raw,m,d,None))


if __name__ == '__main__':
    from runpy import run_path
    import panel
    panel.run = predict
    run_path('smoke.py',run_name='__main__')
