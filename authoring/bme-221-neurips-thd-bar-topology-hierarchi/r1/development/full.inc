    def forward(self, frame):
        return estimate(self, frame)


import numpy as np


def combine(logits):
    """Eliminate the last index and retain its conditional distribution."""
    m = logits.max(-1, keepdims=True)
    q = np.exp(logits-m)
    d = q.sum(-1, keepdims=True)
    return (m+np.log(d))[...,0], q/d


def advance(old, frame):
    # Axes are pickup, global and three zones. Transition of each zone
    # depends on the NEW global index, so retain that axis throughout.
    p = [frame['switch'],frame['global_p'],*frame['zone_p']]
    y = np.einsum('habcd,hj,ai->jibcd',old,*p[:2],optimize=True)
    for i, trans in enumerate(p[2:],2):
        a = np.moveaxis(y,i,-1)
        y = np.moveaxis(np.einsum('jibck,ikl->jibcl',a,trans),-1,i)
    return np.log(y)


def prepare(model, frame):
    owner = {}
    model.parents = []
    for level in model.levels:
        model.parents.append(np.array([owner.get(g[0],-1) for g in level]))
        owner = {name:i for i,g in enumerate(level) for name in g}
    atoms = frame['book'] @ ((frame['kernels']+np.eye(6))*.5).transpose(0,2,1)
    path = atoms[0]
    for x in atoms[1:]:
        path = path[...,None,:]+x
    model.path = path.reshape(-1,6)
    # Keep prefix coordinates contiguous during leaf reductions.
    leaf_first = np.moveaxis(path,4,0).reshape(-1,6)
    model.features = np.ascontiguousarray(np.column_stack((leaf_first,
        leaf_first[:, I]*leaf_first[:, J])).T)
    model.env = np.linalg.norm(model.path.reshape(-1,3,2),axis=-1)
    model.state = np.zeros((3,5,5,5,5))
    model.state.flat[0] = 1.
    model.gain = np.zeros((90,3))
    model.var = np.tile(np.eye(3),(90,1,1))
    model.age = np.zeros(90)


I, J = np.triu_indices(6)


def demix(frame):
    # Separate the monitor subspace outside the EEG bank. Keep the
    # within-bank projection as an uncertain, correlated contaminant.
    bank, aux, y = frame['bank'], frame['aux'], frame['eeg']
    mix = aux @ bank.T / 100
    q, r = np.linalg.qr((aux-mix@bank).T)
    H = np.vstack([mix.T, r])
    design = np.vstack([bank, q.T])
    weights = np.ones_like(y)
    for cutoff in (18., 8., 5.8, 5.8, None):
        weighted = weights[:,None,:]*design
        inv = np.linalg.inv(weighted @ design.T)
        z = (inv @ weighted @ y[:,:,None])[...,0]
        if cutoff:
            weights = (np.abs(y-z@design) < cutoff).astype(float)
    noise = 2.3*inv
    noise[:,range(6),range(6)] += frame['sigma']**2
    return z, H, noise


def component(model, z, H, noise, field, mean, var, prior):
    # Condition on a path and pickup. Gain uncertainty induces a dense
    # covariance, including cross terms between the two subspaces.
    cov = noise + H @ var @ H.T
    prec = np.linalg.inv(cov)
    x = (z-mean@H.T)[:,None,:] - field
    xp = x @ prec
    w = prec[:,I,J]*np.where(I==J,-.5,-1.)
    terms = np.concatenate([xp[:,:,:6], np.broadcast_to(w[:,None],(*x.shape[:2],21))],axis=2)
    ll = terms.reshape(-1,27) @ model.features
    ll = ll.reshape(len(x),3,3125)
    ll += (np.log(prior)[:,None] - .5*(np.linalg.slogdet(cov)[1][:,None]+(x*xp).sum(2)))[:,:,None]
    reg = var @ H.T @ prec
    base = mean[:,None,:] + x @ reg.transpose(0,2,1)
    residual = var - reg @ H @ var
    return ll, (base, reg[:,:,:6], residual)


def evidence(model, frame):
    rows = np.array([standard_1020.index(ch) for ch in frame['names']],dtype=int)
    model.age += 1
    if not len(rows):
        return rows, np.empty((0,3,5,5,5,5,5)), []
    z, H, noise = demix(frame)
    field = np.pad(frame['field'].transpose(1,0,2),((0,0),(0,0),(0,3)))
    age = model.age[rows]
    keep = .93**age
    pred = model.var[rows]+(.05**2*age[:,None,None])*np.eye(3)
    ll, cont = component(model,z,H,noise,field,model.gain[rows],pred,keep)
    jump, reset = component(model,z,H,noise,field,np.zeros_like(model.gain[rows]),
                            np.broadcast_to(np.eye(3),pred.shape),1-keep)
    peak = np.maximum(ll,jump)
    np.exp(ll-peak,out=ll)
    np.exp(jump-peak,out=jump)
    total = ll+jump
    ll /= total
    peak += np.log(total)
    return rows, np.moveaxis(peak.reshape(len(rows),3,5,5,5,5,5),2,-1), [(ll,cont),(1-ll,reset)]


def assimilate(model, rows, branches, mass):
    if not branches:
        return
    # Posterior moments of the gains under all paths, pickup states and
    # reset hypotheses. Collapse only after spatial and temporal evidence.
    joint = np.moveaxis(mass[rows],-1,2).reshape(len(rows),3,3125)
    first = second = 0.
    for resp,(base,reg,residual) in branches:
        w = joint*resp
        count = w.sum(-1)
        stat = w.reshape(-1,3125) @ model.features.T
        stat = stat.reshape(len(rows),3,27)
        corr = stat[:,:,:6] @ reg.transpose(0,2,1)
        first += (base*count[:,:,None]-corr).sum(1)
        raw = np.zeros((len(rows),6,6))
        raw[:,I,J] = raw[:,J,I] = stat[:,:,6:].sum(1)
        cross = base.transpose(0,2,1) @ (.5*base*count[:,:,None]-corr)
        second += (residual*count.sum(1)[:,None,None] + cross + cross.transpose(0,2,1)
                   + reg @ raw @ reg.transpose(0,2,1))
    model.gain[rows] = first
    model.var[rows] = second - first[:,:,None]*first[:,None,:]
    model.age[rows] = 0


def estimate(model, frame):
    if not hasattr(model,'state'):
        prepare(model,frame)
    forecast = advance(model.state,frame)
    rows, ll, branches = evidence(model,frame)
    # Unmeasured leaves have unit likelihood for every prefix.
    edges = frame['local_p'][48:,None,None,None,None,:,:]
    ll += np.log(edges[rows])
    msg, q = combine(ll)
    leaves = np.broadcast_to(edges,(90,3,5,5,5,5,5)).copy()
    leaves[rows] = q
    cond = {4: leaves}
    ll = np.zeros((36,3,5,5,5,5))
    for j,leaf in enumerate(rows):
        ll[model.parents[4][leaf]] += msg[j]
    # Within each zone the path prefix is a separator. Messages are
    # indexed by that prefix and pickup, retaining inter-zone dependence.
    for level, offset in [(3,12),(2,0)]:
        edges = frame['local_p'][offset:offset+len(ll)]
        ll += np.log(edges).reshape((len(ll),)+(1,)*level+(5,5))
        msg, cond[level] = combine(ll)
        ll = np.zeros((ch_nums[level-1],)+msg.shape[1:])
        for j, parent in enumerate(model.parents[level]):
            ll[parent] += msg[j]
    for i in range(3):
        shape = [3,5,1,1,1]
        shape[i+2] = 5
        forecast += ll[i].reshape(shape)
    forecast -= forecast.max()
    post = np.exp(forecast)
    model.state = post = post/post.sum()
    probs = [post.sum((0,2,3,4))[None]]
    mass = np.stack([post.sum(tuple(j for j in (2,3,4) if j!=i)) for i in (2,3,4)])
    probs.append(mass.sum((1,2)))
    for level in (2,3,4):
        mass = cond[level]*mass[model.parents[level],...,None]
        probs.append(mass.reshape(len(mass),-1,5).sum(1))
    assimilate(model, rows, branches, mass)
    amplitude = mass.sum(1).reshape(90,-1) @ model.env
    return np.vstack(probs), amplitude
