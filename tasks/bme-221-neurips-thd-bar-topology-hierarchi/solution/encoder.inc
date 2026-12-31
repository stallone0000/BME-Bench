    def forward(self, frame):
        # These small batched products do not benefit from BLAS worker
        # synchronization. Restore the caller's settings before returning.
        with pools.limit(limits=1, user_api="blas"):
            return estimate(self, frame)


import numpy as np
from threadpoolctl import ThreadpoolController

pools = ThreadpoolController()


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
    model.region = model.parents[3][model.parents[4]]
    # Keep prefix coordinates contiguous during leaf reductions.
    leaf_first = np.moveaxis(path,4,1).reshape(-1,6)
    model.features = np.ascontiguousarray(np.column_stack((leaf_first,
        leaf_first[:, I]*leaf_first[:, J])).T).reshape(27,5,625).transpose(1,0,2).copy()
    model.env = np.linalg.norm(model.path.reshape(5,625,3,2),axis=-1)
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
    scale = np.asarray(frame.get("read_gain",1.)).reshape(-1,1,1)
    for cutoff in (18., 8., 5.8, 5.8, None):
        weighted = weights[:,None,:]*design
        inv = np.linalg.inv(weighted @ design.T + np.eye(9)*1.e-7)
        z = (inv @ weighted @ y[:,:,None])[...,0]
        if cutoff:
            weights = (np.abs(y-z@design) < cutoff/scale[:,:,0]).astype(float)
    noise = 2.3*inv/(scale**2)
    noise[:,range(6),range(6)] += frame['sigma']**2
    return z, H, noise


def component(z, H, noise, field, mean, var, prior):
    # Condition on a path and pickup. Gain uncertainty induces a dense
    # covariance, including cross terms between the two subspaces.
    cov = noise + H @ var @ H.T
    prec = np.linalg.inv(cov)
    x = (z-mean@H.T)[:,None,:] - field
    xp = x @ prec
    w = prec[:,I,J]*np.where(I==J,-.5,-1.)
    terms = np.concatenate([xp[:,:,:6], np.broadcast_to(w[:,None],(*x.shape[:2],21))],axis=2)
    bias = np.log(prior)[:,None] - .5*(np.linalg.slogdet(cov)[1][:,None]+(x*xp).sum(2))
    reg = var @ H.T @ prec
    base = mean[:,None,:] + x @ reg.transpose(0,2,1)
    residual = var - reg @ H @ var
    return terms, bias, (base, reg[:,:,:6], residual)


def screen(model, rows, frame, forecast, components):
    # A coarse pass observes one precise channel from each available
    # region. These subtrees are independent given their zone and root.
    if len(rows) < 6:
        return np.indices((3,5)).reshape(2,-1)
    groups = model.region[rows]
    order = np.lexsort((rows,frame["sigma"].sum(1)))
    chosen = order[np.unique(groups[order],return_index=True)[1]]
    c = rows[chosen]
    local = frame["local_p"]
    a = local[model.region[c]]
    b = local[12+model.parents[4][c]]
    d = local[48+c]
    path_prior = (a[:,:,:,None,None]*b[:,None,:,:,None]*d[:,None,None,:,:])
    log_prior = np.log(path_prior.transpose(0,4,1,2,3).reshape(len(c),1,1,625))
    scores = []
    for terms,bias,_ in components:
        x = terms[chosen].reshape(-1,27) @ model.features
        scores.append(x.reshape(5,len(c),3,625).transpose(1,2,0,3)+bias[chosen,:,None,None])
    shape = (len(c),3,5,5,5,25)
    parts = [(s+log_prior).reshape(shape) for s in scores]
    peak = np.maximum(*(p.max((3,5),keepdims=True) for p in parts))
    total = sum(np.exp(p-peak).sum((3,5)) for p in parts)
    msg = peak[:,:,:,0,:,0] + np.log(total)
    rough = forecast.copy()
    for i, zone in enumerate(model.parents[2][groups[chosen]]):
        shape = [3,5,1,1,1]
        shape[zone+2] = 5
        rough += msg[i].reshape(shape)
    joint = np.exp(rough-rough.max()).sum((2,3,4))
    count = min(3, np.count_nonzero(joint > joint.max()*1.e-11))
    return np.unravel_index(np.argsort(-joint.ravel())[:count],(3,5))


def evidence(model, frame, rows, forecast):
    if not len(rows):
        u,r = np.indices((3,5)).reshape(2,-1)
        return u,r,np.empty((0,15,5,5,5,5)), []
    z, H, noise = demix(frame)
    field = np.pad(frame['field'].transpose(1,0,2),((0,0),(0,0),(0,3)))
    age = model.age[rows]
    keep = .93**age
    pred = model.var[rows]+(.05**2*age[:,None,None])*np.eye(3)
    components = [component(z,H,noise,field,model.gain[rows],pred,keep),
                  component(z,H,noise,field,np.zeros_like(model.gain[rows]),
                            np.broadcast_to(np.eye(3),pred.shape),1-keep)]
    u,r = screen(model,rows,frame,forecast,components)
    scores = []
    branches = []
    for terms,bias,(base,reg,residual) in components:
        scores.append((terms.transpose(1,0,2)[u] @ model.features[r]).transpose(1,0,2)
                      + bias[:,u,None])
        branches.append((base[:,u],reg,residual))
    ll,jump = scores
    peak = np.maximum(ll,jump)
    np.exp(ll-peak,out=ll)
    np.exp(jump-peak,out=jump)
    total = ll+jump
    ll /= total
    peak += np.log(total)
    return u,r,np.moveaxis(peak.reshape(len(rows),len(r),5,5,5,5),2,-1), list(zip((ll,1-ll),branches))


def assimilate(model, rows, branches, mass, r):
    if not branches:
        return
    # Posterior moments of the gains under all paths, pickup states and
    # reset hypotheses. Collapse only after spatial and temporal evidence.
    joint = np.moveaxis(mass[rows],-1,2).reshape(len(rows),len(r),625)
    first = second = 0.
    for resp,(base,reg,residual) in branches:
        w = joint*resp
        count = w.sum(-1)
        stat = (w.transpose(1,0,2) @ model.features[r].transpose(0,2,1)).transpose(1,0,2)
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


def infer(model, frame, forecast, rows, update):
    u,r,ll,branches = evidence(model,frame,rows,forecast)
    k = len(r)
    edges = frame['local_p'][48:,None,None,None,:,:]
    ll += np.log(edges[rows])
    msg, q = combine(ll)
    leaves = np.broadcast_to(edges,(90,k,5,5,5,5)).copy()
    leaves[rows] = q
    cond = {4: leaves}
    ll = np.zeros((36,k,5,5,5))
    for j,leaf in enumerate(rows):
        ll[model.parents[4][leaf]] += msg[j]
    for level, offset in [(3,12),(2,0)]:
        edges = frame['local_p'][offset:offset+len(ll)]
        ll += np.log(edges).reshape((len(ll),)+(1,)*(level-1)+(5,5))
        msg, cond[level] = combine(ll)
        ll = np.zeros((ch_nums[level-1],)+msg.shape[1:])
        for j, parent in enumerate(model.parents[level]):
            ll[parent] += msg[j]
    logits = forecast[u,r].copy()
    for i in range(3):
        shape = [k,1,1,1]
        shape[i+1] = 5
        logits += ll[i].reshape(shape)
    post = np.exp(logits-logits.max())
    post /= post.sum()
    if update:
        model.state.fill(0.)
        model.state[u,r] = post
    probs = [model.state.sum((0,2,3,4))[None]]
    mass = np.stack([post.sum(tuple(j for j in (1,2,3) if j!=i)) for i in (1,2,3)])
    probs.append(mass.sum(1))
    for level in (2,3,4):
        mass = cond[level]*mass[model.parents[level],...,None]
        probs.append(mass.reshape(len(mass),-1,5).sum(1))
    if not update:
        return u,r,mass
    assimilate(model, rows, branches, mass, r)
    amplitude = mass.reshape(90,-1) @ model.env[r].reshape(-1,3)
    return np.vstack(probs), amplitude

def subset(f,mask):
    return dict(f, names=[n for n,use in zip(f['names'],mask) if use],
                read_gain=f.get('read_gain',np.ones(len(mask)))[mask], eeg=f['eeg'][mask], sigma=f['sigma'][mask], field=f['field'][:,mask])


def predict_clean(model, frame, forecast, rows, fixed):
    """Predict unlocked channels from the synchronous part of this packet."""
    u,r,mass = infer(model,subset(frame,fixed),forecast,rows[fixed],False)
    k = len(r)
    mass = np.moveaxis(mass[rows[~fixed]],-1,2).reshape(-1,k,625)
    feat = model.features[r].transpose(0,2,1)
    stat = (mass.transpose(1,0,2) @ feat).transpose(1,0,2)
    field = frame['field'][u][:,~fixed].transpose(1,0,2)
    mu = stat[:,:,:6]
    half = mu + .5*mass.sum(-1,keepdims=True)*field
    cross = field.transpose(0,2,1) @ half
    mean = (2*half-mu).sum(1)
    raw = np.zeros((len(mu),6,6))
    raw[:,I,J] = raw[:,J,I] = stat[:,:,6:].sum(1)
    var = raw+cross+cross.transpose(0,2,1)-mean[:,:,None]*mean[:,None,:]
    var[:,range(6),range(6)] += frame['sigma'][~fixed]**2 + .12
    return mean,var


def synchronize(model, frame, forecast, rows, prior, first=None):
    # Carry lane uncertainty through gaps. The three scales and seven
    # shifts are joint hypotheses, shared across anatomical regions.
    if first is None:
        model.lanes = prior.copy()
        unlocked = rows%3 != 0
        context = frame
    else:
        context = first
        lane = (2*(rows//3) + rows%3 - 1)%30
        unlocked = (rows%3 != 0) & (model.lanes.max(1)[lane]<.96)
    if not unlocked.any():
        return context
    ix = rows[unlocked]
    lane = (2*(ix//3) + ix%3 - 1)%30
    group = np.eye(30)[lane].T
    mean,var = predict_clean(model,context,forecast,rows,~unlocked)
    sub = subset(frame,unlocked)
    bank = frame['bank']
    aux = frame['aux']
    mix = aux @ bank.T/100
    outside = aux-mix@bank
    y = sub['eeg']
    x = y @ bank.T/100
    for width in (16.,7.,4.,4.):
        resid = y-x@bank
        x += np.clip(resid,-width,width) @ bank.T/100

    shifts = np.arange(-3,4)
    scales = np.array([.78,1.,1.28])
    age = model.age[ix]
    keep = .91**age
    g = model.gain[ix]
    V = model.var[ix] + (.05**2*age[:,None,None])*np.eye(3)
    if np.linalg.norm(outside) > 7:
        # Broadband OOB correlations resolve the circular read pointer.
        residual = np.clip(y-x@bank,-16.,16.)
        taps = np.stack([np.roll(outside,j,axis=1) for j in shifts])
        corr = residual @ taps.reshape(-1,200).T
        lag = np.argmax(group @ (corr.reshape(len(ix),7,3)**2).sum(-1),1)
        sub['eeg'] = unroll(y,shifts[lag[lane]])
        z,H,noise = demix(sub)
        inv = np.linalg.pinv(H[6:])
        raw_gain = z[:,6:] @ inv.T
        clean = z[:,:6]-raw_gain@mix
        var += mix.T @ (inv@noise[:,6:,6:]@inv.T) @ mix
        data = np.column_stack((clean,raw_gain))[:,None,:]
        center = np.column_stack((mean,g))
        cov = np.zeros((len(ix),9,9))
        cov[:,:6,:6] = var
        cov[:,6:,6:] = V+.001*np.eye(3)
        reset = cov.copy()
        reset[:,6:,6:] = np.eye(3)
        fresh = np.column_stack((mean,np.zeros_like(g)))
    else:
        # Narrowband observations rotate in pairs. Marginalize uncertain
        # contact and the synchronous sub-tree before pooling lane evidence.
        rot = np.stack([bank @ np.roll(bank,j,axis=1).T/100 for j in shifts])
        data = (x @ rot).transpose(1,0,2)
        center = mean + g @ mix
        fresh = mean
        cov = var + mix.T @ V @ mix
        reset = var + mix.T @ mix

    obs = (data[:,:,None,:] / scales[None,None,:,None]).reshape(len(ix),-1,data.shape[-1])
    def density(m,v):
        diff = obs - m[:,None,:]
        return -.5*((diff @ np.linalg.inv(v)*diff).sum(-1)+np.linalg.slogdet(v)[1][:,None])
    ll = np.logaddexp(density(center,cov)+np.log(keep[:,None]),
                      density(fresh,reset)+np.log1p(-keep[:,None]))
    ll -= data.shape[-1]*np.log(np.tile(scales,data.shape[1]))
    if data.shape[1] == 1:
        score = np.full((30,7,3),-np.inf)
        score[np.arange(30),lag] = group@ll
        score = score.reshape(30,21)
    else:
        score = group@ll
    score[group.sum(1)==0] = 0.
    score = .85*score+np.log(prior)
    _,prob = combine(score)
    present = group.sum(1)>0
    model.lanes[present] = prob[present]
    state = np.argmax(prob,axis=1)[lane]
    scale = scales[state%3]
    aligned = context['eeg'].copy()
    aligned[unlocked] = unroll(y, shifts[state//3])/scale[:,None]
    sd = context['sigma'].copy()
    sd[unlocked] = np.sqrt(sd[unlocked]**2 + 4*(1-prob.max(1)[lane,None]))
    gain = context.get("read_gain",np.ones(len(rows))).copy()
    gain[unlocked] = scale
    return dict(frame,eeg=aligned,sigma=sd,read_gain=gain)


def unroll(y,shift):
    return np.take_along_axis(y,(np.arange(200)+shift[:,None])%200,axis=1)


def estimate(model,frame):
    if not hasattr(model,'state'):
        prepare(model,frame)
        model.lanes = np.full((30,21),1/21.)
    forecast = advance(model.state,frame)
    model.age += 1
    rows = np.array([standard_1020.index(ch) for ch in frame['names']],dtype=int)
    prior = .56*model.lanes + .44/21
    aligned = synchronize(model,frame,forecast,rows,prior)
    # Revisit ambiguous lanes using the ones with decisive evidence as
    # additional anchors. All likelihoods use the same one-step prior.
    aligned = synchronize(model,frame,forecast,rows,prior,aligned)
    return infer(model,aligned,forecast,rows,True)
