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
    model.features = np.ascontiguousarray(np.column_stack((leaf_first,leaf_first**2)).T)
    model.env = np.linalg.norm(model.path.reshape(-1,3,2),axis=-1)
    model.state = np.zeros((3,5,5,5,5))
    model.state.flat[0] = 1.


def evidence(model, frame):
    # Subtracting a pickup hypothesis changes the observation norm.
    rows = [standard_1020.index(ch) for ch in frame['names']]
    obs = frame['eeg'] @ frame['bank'].T / 100
    x = (obs-frame['field']).transpose(1,0,2).reshape(-1,6)
    w = np.repeat(frame['sigma']**-2,3,axis=0)
    ll = np.column_stack((w*x,-.5*w)) @ model.features
    ll -= .5*(w*x*x).sum(1,keepdims=True)
    return rows, np.moveaxis(ll.reshape(len(rows),3,5,5,5,5,5),2,-1)


def estimate(model, frame):
    if not hasattr(model,'state'):
        prepare(model,frame)
    model.state.fill(1./model.state.size)
    forecast = advance(model.state,frame)
    rows, ll = evidence(model,frame)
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
    amplitude = mass.sum(1).reshape(90,-1) @ model.env
    return np.vstack(probs), amplitude
