from scipy.linalg import solve, svd


def recover(data, train_betas, response, state):
    packs,basis,spread,rank = state
    S = data['event'].max()+1
    V = train_betas.shape[1]
    _, d, vt = svd(train_betas,full_matrices=False)
    load = (d[:rank,None]*vt[:rank])/np.sqrt(len(train_betas))
    var = max(.006,np.mean(d[rank:]**2)/len(train_betas)-.0033) if rank<V else .02
    beta = np.zeros((S,V))
    eye = np.eye(S)
    noise = .17
    for step in range(7):
        normal = noise*np.eye(rank*S)
        rhs = np.zeros((S,rank))
        blocks = []
        for p,(col, runs) in enumerate(packs):
            gram = np.zeros((S,S))
            score = np.zeros((S,col.sum()))
            for r,(fixed,variable,y) in enumerate(runs):
                if step == 0:
                    coef = basis.T@response[r,p]
                else:
                    a = (fixed + variable @ beta[:,col]).reshape(len(spread),-1)
                    penalty = .28/spread**2
                    coef = solve(a@a.T+np.diag(penalty),a@y.ravel(),assume_a='pos')
                    response[r,p] = basis@coef
                    response[r,p,0] = 0
                design = np.einsum('i,ijk->jk',coef,variable)
                residual = y - np.einsum('i,ijk->jk',coef,fixed)
                gram += design.T@design
                score += design.T@residual
            # Eliminate voxel-private deviations before combining parcels.
            inv = solve(eye+var/noise*gram,eye,assume_a='pos')
            W = load[:,col]
            normal += np.kron(inv@gram,W@W.T)
            rhs += (inv@score)@W.T
            blocks.append((col,inv,score))
        latent = solve(normal,rhs.ravel(),assume_a='pos').reshape(S,rank)
        for col,inv,score in blocks:
            beta[:,col] = inv@(latent@load[:,col]+var/noise*score)
    return beta
