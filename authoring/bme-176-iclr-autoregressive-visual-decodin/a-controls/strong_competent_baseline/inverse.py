from scipy.special import logsumexp


def infer(p):
    r = p['seen']
    n = p['eeg'].shape[1]
    factors = [terms(p,j) for j in range(r)]
    props = proposal(p,factors)
    start, trans = schedule(p)
    # Forward-backward over every phase and pair, retaining the adjacent
    # repetition evidence for both target and foil under the drift estimate.
    alpha = [start+props[0][-1]]
    links = []
    for i in range(r-1):
        same,opp = interaction(props[i],props[i+1])
        block = np.concatenate((np.concatenate((same,opp),2),
                                np.concatenate((opp,same),2)),1)
        link = block+trans[i]+props[i+1][-1][:,None]
        alpha.append(logsumexp(alpha[-1][:,:,None]+link,axis=1))
        links.append(link)
    beta = np.zeros_like(alpha[0])
    post = []
    for i in reversed(range(r)):
        post.append(softmax(alpha[i]+beta,axis=1))
        if i:
            beta = logsumexp(links[i-1]+beta[:,None],axis=2)
    marginal = np.stack(post[::-1],axis=1)
    target = np.tile(np.eye(6)[PAIR[:,0]],(2,1))
    P = marginal @ target
    # Include the exact shared pickup and diode terms in the soft
    # information filter, with separate fits for each initial association.
    Q = np.broadcast_to(np.eye(20),(n,20,20)).copy()
    h = np.zeros((n,20))
    for i in range(1,r):
        Q += np.einsum('ns,sij->nij',marginal[:,i],factors[i][0])
        h += np.einsum('ns,nsi->ni',marginal[:,i],factors[i][1])
    q,g = factors[0][:2]
    M = np.empty((n,6,8))
    for j in range(6):
        sl = slice(j*5,j*5+5)
        mean = np.linalg.solve(Q[:,None]+q[sl],(h[:,None]+g[:,sl])[...,None])[...,:8,0]
        M[:,j] = np.einsum('ns,nsd->nd',marginal[:,0,sl],mean)/np.maximum(P[:,0,j,None],1e-30)
    for i in range(r,6):
        P = np.concatenate((P,(P[:,-1] @ p['transition'][i-1])[:,None]),axis=1)
    return P,M.clip(-12,12)
