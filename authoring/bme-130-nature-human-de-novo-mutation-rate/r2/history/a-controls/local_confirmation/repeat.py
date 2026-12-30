def noise(d,q):
    return .01/64 + (.99/(1+2*q+2*q*q))*np.where(d<=2,q**np.minimum(d,2),0.)


def measure(p, means, distances, best):
    # Sorted observations. The factor of two for a tie is constant over hypotheses.
    a = noise(distances,p.decay[:,:,None,None,None,:,None,None])
    normal = a[...,0,0]*a[...,1,1] + a[...,1,0]*a[...,0,1]
    lost = a[...,0,0]*a[...,0,1] + a[...,1,0]*a[...,1,1]
    d = p.dropout[:,:,None,None,None,:]
    assay = (1-d)*normal + d*lost
    assay[:,:,:,:,:,1] = np.where((p.calls[:,:,1,0]==0)[:,:,None,None,None],
                                    1.,assay[:,:,:,:,:,1])
    read = assay.prod(-1)

    steps = np.array([.06,.14,.30,.30,.14,.06])
    mu,f = p.risk[:,None],p.father[:,None]
    prior = np.column_stack([1-mu,mu*f*steps,mu*(1-f)*steps])

    # Interpret each descendant marker as a local transmission prior.
    # Use only the three consensus assays for length evidence.
    transfer = p.desc // p.unit[:,None]
    desc = noise(abs(transfer[:,:,None,None,None]-means[:,None]),.04)
    prob = p.link[:,:,None,None]
    offspring = np.where(transfer[:,:,None,None]==0,1.,
                         prob*desc[...,0]+(1-prob)*desc[...,1])
    joint = read.swapaxes(-1,-2) * (offspring*prior[:,None,None,:])[...,None,:]
    like = joint.sum(-1)
    return (np.repeat(like[:,None],4,axis=1),
            np.repeat((joint/like[...,None])[:,None],4,axis=1))
