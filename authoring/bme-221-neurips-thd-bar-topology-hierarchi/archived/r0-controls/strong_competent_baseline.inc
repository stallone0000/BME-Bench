    def forward(self, frame):
        return estimate(self, frame)


import numpy as np




def combine(logits):
    """Optimal subtree scores and traceback choices."""
    j = logits.argmax(-1)
    return logits.max(-1), np.eye(5)[j]


def advance(old, frame):
    # Axes are pickup, global and three zones. Transition of each zone
    # depends on the NEW global index, so retain that axis throughout.
    p = [frame['switch'],frame['global_p'],*frame['zone_p']]
    for i, trans in enumerate(p):
        a = np.moveaxis(old,i,-1)
        if i>1:
            trans = trans[None,:,None,None]
        old = np.moveaxis((a[...,None]+np.log(trans)).max(-2),-1,i)
    return old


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
    model.features = np.ascontiguousarray(np.column_stack((model.path,model.path**2)).T)
    model.env = np.linalg.norm(model.path.reshape(-1,3,2),axis=-1)
    model.state = np.zeros((3,5,5,5,5))
    model.state.flat[0] = 1.
    with np.errstate(divide='ignore'):
        model.state = np.log(model.state)


def evidence(model, frame):
    # Subtracting a pickup hypothesis changes the observation norm.
    rows = [standard_1020.index(ch) for ch in frame['names']]
    obs = frame['eeg'] @ frame['bank'].T / 100
    x = np.zeros((90,3,6))
    x[rows] = (obs-frame['field']).transpose(1,0,2)
    prec = np.zeros((90,1,6))
    prec[rows,0] = frame['sigma']**-2
    x = x.reshape(-1,6)
    w = np.repeat(prec,3,axis=1).reshape(-1,6)
    ll = np.column_stack((w*x,-.5*w)) @ model.features
    ll -= .5*(w*x*x).sum(1,keepdims=True)
    return ll.reshape(90,3,5,5,5,5,5)


def estimate(model, frame):
    if not hasattr(model,'state'):
        prepare(model,frame)
    forecast = advance(model.state,frame)
    ll = evidence(model,frame)
    cond = {}
    # Within each zone the path prefix is a separator. Messages are
    # indexed by that prefix and pickup, retaining inter-zone dependence.
    for level, offset in [(4,48),(3,12),(2,0)]:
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
    model.state = forecast
    post = np.zeros_like(forecast)
    post.flat[forecast.argmax()] = 1.
    probs = [post.sum((0,2,3,4))[None]]
    mass = np.stack([post.sum(tuple(j for j in (2,3,4) if j!=i)) for i in (2,3,4)])
    probs.append(mass.sum((1,2)))
    for level in (2,3,4):
        mass = cond[level]*mass[model.parents[level],...,None]
        probs.append(mass.reshape(len(mass),-1,5).sum(1))
    amplitude = mass.sum(1).reshape(90,-1) @ model.env
    return np.vstack(probs), amplitude
