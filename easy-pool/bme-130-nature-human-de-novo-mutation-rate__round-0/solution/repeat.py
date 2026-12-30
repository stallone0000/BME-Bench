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
