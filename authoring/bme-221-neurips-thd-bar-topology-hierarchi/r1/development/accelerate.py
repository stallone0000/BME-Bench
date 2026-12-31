import os
from pathlib import Path
s=Path('r1/full.inc').read_text()
s=s.replace('    model.path = path.reshape(-1,6)','    model.path = path.reshape(-1,6)\n    model.region = model.parents[3][model.parents[4]]')
s=s.replace('np.moveaxis(path,4,0)','np.moveaxis(path,4,1)').replace('leaf_first[:, J])).T)','leaf_first[:, J])).T).reshape(27,5,625).transpose(1,0,2).copy()').replace('model.path.reshape(-1,3,2)','model.path.reshape(5,625,3,2)')
s=s.replace('def component(model, z','def component(z')
i=s.index('    ll = terms')
j=s.index('    reg =',i)
s=s[:i]+'''    bias = np.log(prior)[:,None] - .5*(np.linalg.slogdet(cov)[1][:,None]+(x*xp).sum(2))
'''+s[j:]
s=s.replace('    return ll, (base','    return terms, bias, (base')
i=s.index('def evidence')
j=s.index('    age =',i)
s=s[:i]+'''def screen(model, rows, frame, forecast, components):
    # A coarse pass observes one precise channel from each available
    # region. These subtrees are independent given their zone and root.
    if len(rows) < 16:
        return np.indices((3,5)).reshape(2,-1)
    groups = model.region[rows]
    order = np.argsort(frame["sigma"].sum(1),kind="stable")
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
    ll = np.logaddexp(*scores)+log_prior
    ll = ll.reshape(len(c),3,5,5,5,25).transpose(0,1,2,4,3,5).reshape(len(c),3,5,5,125)
    peak = ll.max(-1)
    msg = peak+np.log(np.exp(ll-peak[...,None]).sum(-1))
    rough = forecast.copy()
    for i, zone in enumerate(model.parents[2][groups[chosen]]):
        shape = [3,5,1,1,1]
        shape[zone+2] = 5
        rough += msg[i].reshape(shape)
    joint = np.exp(rough-rough.max()).sum((2,3,4))
    return np.unravel_index(np.argsort(-joint.ravel())[:3],(3,5))


def evidence(model, frame, rows, forecast):
    model.age += 1
    if not len(rows):
        u,r = np.indices((3,5)).reshape(2,-1)
        return u,r,np.empty((0,15,5,5,5,5)), []
    z, H, noise = demix(frame)
    field = np.pad(frame['field'].transpose(1,0,2),((0,0),(0,0),(0,3)))
'''+s[j:]
i=s.index('    ll, cont =')
j=s.index('    peak =',i)
s=s[:i]+'''    components = [component(z,H,noise,field,model.gain[rows],pred,keep),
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
'''+s[j:]
s=s.replace('return rows, np.moveaxis(peak.reshape(len(rows),3,5,5,5,5,5),2,-1), [(ll,cont),(1-ll,reset)]','return u,r,np.moveaxis(peak.reshape(len(rows),len(r),5,5,5,5),2,-1), list(zip((ll,1-ll),branches))')
s=s.replace('def assimilate(model, rows, branches, mass):','def assimilate(model, rows, branches, mass, r):').replace('reshape(len(rows),3,3125)','reshape(len(rows),len(r),625)')
s=s.replace('stat = w.reshape(-1,3125) @ model.features.T\n        stat = stat.reshape(len(rows),3,27)','stat = (w.transpose(1,0,2) @ model.features[r].transpose(0,2,1)).transpose(1,0,2)')
s=s[:s.index('    rows, ll, branches')] + '''    rows = np.array([standard_1020.index(ch) for ch in frame['names']],dtype=int)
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
    model.state.fill(0.)
    model.state[u,r] = post
    probs = [model.state.sum((0,2,3,4))[None]]
    mass = np.stack([post.sum(tuple(j for j in (1,2,3) if j!=i)) for i in (1,2,3)])
    probs.append(mass.sum(1))
    for level in (2,3,4):
        mass = cond[level]*mass[model.parents[level],...,None]
        probs.append(mass.reshape(len(mass),-1,5).sum(1))
    assimilate(model, rows, branches, mass, r)
    amplitude = mass.reshape(90,-1) @ model.env[r].reshape(-1,3)
    return np.vstack(probs), amplitude
'''
Path(os.environ['t']+'/solution/encoder.inc').write_text(s)
