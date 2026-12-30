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
    target = p.probe // p.unit[:,None]
    matches = (means[:,None] == target[:,:,None,None,None]).sum(-1)
    hit = .025+.4375*matches
    counts = hit**p.support[:,:,None,None]*(1-hit)**(p.reads-p.support)[:,:,None,None]
    counts /= counts.max((2,3),keepdims=True)

    steps = np.array([.06,.14,.30,.30,.14,.06])
    mu,f = p.risk[:,None],p.father[:,None]
    prior = np.column_stack([1-mu,mu*f*steps,mu*(1-f)*steps])

    # Sum over a secondary length change only on the affected transmitted copy.
    transfer = p.desc // p.unit[:,None]
    diff = transfer[:,:,None,None,None]-means[:,None]
    direction = np.sign(means-means[:,:,:1])[:,None]
    q = p.recur[:,None,None,None,None]
    desc = ((1-q)*noise(abs(diff),.04) +
            q*(.82*noise(abs(diff-direction),.04)+.18*noise(abs(diff+direction),.04)))
    desc = np.where(transfer[:,:,None,None,None]==0,1.,desc)
    pick = np.zeros((4,p.valid.shape[1]),int)
    pick[:,p.tracked] = np.arange(4)[:,None] >> [1,0] & 1
    chosen = desc[:,np.arange(pick.shape[1]),:,:,pick].transpose(2,0,1,3,4)
    local = read.swapaxes(-1,-2)*counts[...,None,:]
    local = local[:,None]*chosen[...,None,:]

    # Conditional event prior indexed by listed pair and latent parental clone.
    side = (p.candidate-1)//6
    allele = (np.arange(4) >> (1-side[:,None])) & 1
    express = p.fraction[:,None,None]*(allele[:,:,None]==[-1,0,1])
    proposed = np.eye(13)[p.candidate]
    mix = prior[:,None,None,:]+express[...,None]*(proposed-prior)[:,None,None,:]
    joint = local[...,None,:]*mix[:,None,None,:,None,:,:]
    like = joint.sum(-1)
    return like, joint/like[...,None]
