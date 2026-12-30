from scipy.special import logsumexp
import numpy as np


def infer(p):
    r = p['seen']
    n = p['eeg'].shape[1]
    factors = [terms(p,i) for i in range(r)]
    # Fit the Markov approximation with the correct one and two run laws.
    # Retain all 30 ordered associations and all 900 adjacent links.
    with np.errstate(divide='ignore'):
        links = [np.log(p['pair_transition'][i])+interaction(factors[i],factors[i+1])
                 for i in range(r-1)]
        alpha = [np.log(p['initial'][PAIR[:,0]]/5)+factors[0][-1]]
    for i,link in enumerate(links):
        alpha.append(factors[i+1][-1]+logsumexp(alpha[i][:,:,None]+link,axis=1))
    beta = np.zeros_like(alpha[-1])
    post = []
    for i in reversed(range(r)):
        logm = alpha[i]+beta
        post.append(np.exp(logm-logsumexp(logm,axis=1,keepdims=True)))
        if i:
            beta=logsumexp(links[i-1]+(beta+factors[i][-1])[:,None],axis=2)
    marginal=np.stack(post[::-1],axis=1)
    P=marginal@np.eye(6)[PAIR[:,0]]
    # Marginal-weighted precision fusion, conditioning first on each target slot.
    Q=np.broadcast_to(np.eye(16),(n,16,16)).copy()
    h=np.zeros((n,16))
    for x,(q,g,c,u) in zip(marginal.transpose(1,0,2)[1:],factors[1:]):
        Q+=np.einsum('ns,sij->nij',x,q)
        h+=np.einsum('ns,nsi->ni',x,g)
    q,g,c,u=factors[0]
    all_m=np.linalg.solve(Q[:,None]+q,(h[:,None]+g)[...,None])[...,:8,0]
    m=np.einsum('ns,nsd,sj->njd',marginal[:,0],all_m,np.eye(6)[PAIR[:,0]])
    m/=np.maximum(P[:,0,:,None],1e-30)
    for i in range(r,6):
        P=np.concatenate((P,(P[:,-1]@p['transition'][i-1])[:,None]),1)
    return P,m.clip(-12,12)
