#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def reconcile(/,$d' reranker.py
cat >> reranker.py <<'PY'
    def reconcile(self, case):
        from itertools import permutations
        from scipy.special import expit, softmax
        depth, alt = case['depth'], case['alt']
        n, k, _ = depth.shape
        b = n - 1
        orders = np.array(list(permutations(range(k))))
        incidence = np.eye(k)[orders].reshape(len(orders), -1)
        def permutations_of(x):
            return x.reshape(b,-1) @ incidence.T
        def marginal(z):
            return (softmax(z,axis=1) @ incidence).reshape(b,k,k)

        # Accession overlap and collection-date reliability vary by chart.
        a = case['affinity'][k:,:k].reshape(b,k,k).transpose(0,2,1)
        fields = np.clip((a-.17)/.56,0,3)
        dates = calendar(case['day'], orders)
        external = permutations_of(1.7*fields) + dates
        qc = case['qc']
        x = np.linspace(-1,1,12)
        y = qc['ladder'] - qc['reference'][:,None,:]
        center = y.mean(2)
        loss = -(y @ x)/(x @ x)
        shape = y - center[...,None] + loss[...,None]*x
        # Project out common probe and run effects. In repeat sections the
        # block's dosage profile, degradation and cellularity persist.
        purity = case['purity']
        traits = np.stack([center+.42*loss,loss,purity],axis=2)
        data = np.concatenate([shape,traits],axis=2)
        noise = np.array([.33]*12+[.78,.34,.134])
        spread = np.array([.14]*12+[.42,.25,.105])
        u = (data-data.mean(1,keepdims=True))/noise
        shrink = (noise/spread)**2

        # Read support for regional vs truncal somatic markers.
        f = np.clip(.4*purity[:,:,None]+.011,.045,.49)
        def likelihood(freq):
            return freq**alt * (1-freq)**(depth-alt)
        no = .94*likelihood(.013) + .06*likelihood(.048)
        yes = .5*(likelihood(.70*f)+likelihood(1.22*f))
        llr = np.log(yes/no).clip(-7,8)
        shared = llr.sum((0,1)) - np.log(.82+.18*np.exp(llr)).sum((0,1))
        prior = .18 + .80*expit(shared-2)
        initial = np.log(prior/(1-prior)) + llr[0]
        evidence = np.expm1(llr[1:])
        def cross(v,w):
            return (v/w) @ u[1:].transpose(0,2,1)
        post = marginal(external + permutations_of(cross(u[0],2+shrink)))
        for step in range(9):
            # Predict each held-out plate from the other eight slices.
            parts = post @ llr[1:]
            cavity = initial + (parts.sum(0)-parts)*min(.95,.36+.18*step)
            rate = expit(cavity)
            dna = np.log1p(rate[:,:,None,:]*evidence[:,None,:,:]).sum(-1)
            z = post @ u[1:]
            other = z.sum(0)-z
            trust = min(1.,.22+.18*step)
            fingerprint = cross(u[0]+trust*other,2+shrink+(b-1)*trust)
            score = external + permutations_of(.84*dna+.90*fingerprint)
            post = .27*post + .73*marginal(score)
        post = marginal(.86*score).clip(0,1)
        return post, release(case, post, center, loss)

def calendar(day, orders):
    from scipy.special import logsumexp
    delta = day[1:,orders]-day[0]
    offsets = np.arange(-75,76,10)
    # Integrate over possible charting offsets; allow occasional unrelated dates.
    error = (delta[:,:,:,None]-offsets)/15
    likelihood = np.log(.022+np.exp(-.5*error**2))
    weight = np.log(.12+np.exp(-.5*(offsets/14)**2))
    return logsumexp(np.nansum(likelihood,axis=2)+weight,axis=2)

def release(case,p,center,loss):
    from scipy.special import ndtr
    from scipy.optimize import linear_sum_assignment
    qc = case['qc']
    b,k,_ = p.shape
    ids = np.full((b,k,2),-1,dtype=int)
    cut = np.full(ids.shape,5.5)
    for t,genes in enumerate(case['panels']):
        for j,g in enumerate(genes):
            for m in case['candidates'][g]:
                if m['planned'] or m['family'] or m['call']=='NA':
                    continue
                i = m['row']
                ids[t,i,j] = m['id']
                if m['call']=='NEG':
                    cut[t,i,j] = 6.

    def consensus(measured):
        aligned = p @ measured[1:,:,None]
        return (aligned.sum(0) + measured[0,:,None] - aligned)/b
    # A block-level prior on purity and length loss stabilizes low-input
    # sections. Combine noisy total-template measurements with length controls.
    inv = p.transpose(0,2,1)
    d = .78*loss[1:,:,None] + .22*(inv @ consensus(loss))
    span = (qc['length_bp'][:,None]-150)/70
    predicted = center[1:,:,None] - d*span + .83*qc['recovery'][:,None] - .04
    bulk = qc['bulk']
    observed = np.isfinite(bulk)
    amount = predicted + .26*np.nan_to_num(bulk-predicted)
    purity = case['purity']
    fraction = .61*purity[1:,None,:,None] + .39*consensus(purity)[:,:,None,:]
    mu = amount[:,None,:,:]+np.log2(fraction)
    sd = np.sqrt(np.where(observed,.27,.32)[:,None,:,:]**2+(.101/fraction)**2)
    good = ndtr((mu-cut[:,None,:,:])/sd)
    # The stricter template requirement leaves less support for negatives.
    benefit = np.where(cut[:,None,:,:] == 6., 1.05, 1.)
    value = benefit*p[:,:,:,None]*good - 1.85*(1-p[:,:,:,None]) - 1.48*(1-good)
    value = np.where(ids[:,None]>=0,value,-1)
    result = np.full_like(ids,-1)
    for t in range(b):
        rows,cols = linear_sum_assignment(-value[t].clip(min=0).sum(-1))
        result[t] = np.where(value[t,rows,cols]>0,ids[t,cols],-1)
    return result
PY
