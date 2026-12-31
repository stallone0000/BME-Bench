#!/bin/bash
set -eu
cp reranker.py standalone.py
sed -i '/^    def reconcile(/,$d' standalone.py
cat >> standalone.py <<'PY'
    def reconcile(self, case):
        from itertools import permutations
        depth, alt = case["depth"], case["alt"]
        n, k, loci = depth.shape
        choices = np.array(list(permutations(range(k))))
        indicator = np.eye(k)[choices].reshape(len(choices), -1)

        def marginal(logits):
            x = logits.reshape(n-1,-1) @ indicator.T
            w = np.exp(x - x.max(1,keepdims=True))
            return ((w/w.sum(1,keepdims=True)) @ indicator).reshape(n-1,k,k)

        # Each document carries up to three fragmentary references. Register
        # profiles are orthogonal. Remove the common component of diffused hits.
        affinity = case['affinity'][k:,:k].reshape(n-1,k,k).transpose(0,2,1)
        tag = np.maximum(0., (affinity-.19)/.56)
        day = case['day']
        delta = day[1:,None,:] - day[0,:,None]
        offset = np.nan_to_num(np.nanmedian(np.c_[delta.reshape(n-1,-1),np.zeros(n-1)], axis=1))
        delta = delta - .60*offset[:,None,None]
        date = -.5*np.minimum(10,np.nan_to_num((delta/29)**2))
        date -= date.mean(1, keepdims=True)
        if np.nanstd(day[1:]) > 58:
            date *= .24
        context = 1.32*tag + date

        # Two competing tissue states per locus. Allow for background
        # and use a small broad error component for damaged DNA.
        f = np.clip(.4*case['purity'][:,:,None]+.011,.045,.49)
        e = .013
        def likelihood(freq):
            return freq**alt * (1-freq)**(depth-alt)
        no = .94*likelihood(e) + .06*likelihood(.048)
        yes = .5*(likelihood(.70*f)+likelihood(1.22*f))
        llr = np.log(yes/no).clip(-7,8)
        # Infer shared trunk versus region-specific variation from all blocks.
        # The rows are shuffled, so integrate across randomly assigned blocks.
        shared = llr.sum((0,1)) - np.log(.82+.18*np.exp(llr)).sum((0,1))
        prior = .18 + .80/(1+np.exp(np.clip(2.-shared,-30,30)))
        initial = np.log(prior/(1-prior)) + llr[0]
        evidence = np.expm1(llr[1:])
        post = marginal(context)
        for step in range(10):
            # Exclude the query batch when predicting its likelihood. Blend
            # uncertain calls gradually to avoid a self-reinforcing hard match.
            parts = post @ llr[1:]
            cavity = initial + (parts.sum(0)-parts)*min(.94,.32+.14*step)
            rate = 1/(1+np.exp(-cavity.clip(-24,24)))
            score = np.log1p(rate[:,:,None,:]*evidence[:,None,:,:]).sum(-1)
            proposed = marginal(context + .88*score)
            post = .35*post + .65*proposed
        post = marginal(.91*(context+.88*score))
        return post.clip(0,1), publish(case,post)

def publish(case,p):
    from scipy.optimize import linear_sum_assignment
    result = np.full((*p.shape[:2],2),-1,dtype=int)
    for t,genes in enumerate(case['panels']):
        slots, rows = linear_sum_assignment(-p[t])
        for j,gene in enumerate(genes):
            evidence = {m['row']:m['id'] for m in case['candidates'][gene]
                        if not (m['family'] or m['planned'] or m['call']=='NA')}
            for s,i in zip(slots,rows):
                if p[t,s,i] >= .61:
                    result[t,s,j] = evidence.get(i,-1)
    return result
PY
sed "s/from reranker import/from standalone import/" smoke.py | python3 -
