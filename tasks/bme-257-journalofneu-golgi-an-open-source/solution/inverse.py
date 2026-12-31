def calibrate(bank, offsets, study):
    from scipy.linalg import solve
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits
    threadpool_limits(1, user_api="blas")

    y, pulses = study['measured'], study['pattern']
    E, F, M = y.shape
    widths = study['width']
    size = np.diff(offsets)
    # Pack the spatial dimension for batched peak selection.
    pos = offsets[:-1,None] + np.minimum(np.arange(size.max()), size[:,None]-1)
    traces = bank[pos]
    observations = [np.where(np.isfinite(v)) for v in y]
    mix = np.full((E,4),.25)
    gain = np.ones((E,20))
    bias = np.zeros((E,M))
    d = study['diameter']
    base = np.log(10*(8/d)**1.3)
    center = np.log(155*(8/d)**.55)
    r, t = base.copy(), center.copy()
    block = 24 + M
    n = E*block + 2*F
    fi = E*block + np.arange(F)
    def incidence(idx, length):
        return csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))),
                          shape=(length, len(idx)))
    rows = [(incidence(f,F),incidence(j,M)) for f,j in observations]
    for step in range(18):
        # Graduated robustification allows the dominant site to move.
        scale = max(.083, .56*.73**step)
        normal = np.eye(n)*.0001
        rhs = np.zeros(n)
        for e, (f,j) in enumerate(observations):
            a = e*block
            cols = slice(a,a+24)
            p = pulses[e]
            af = np.einsum('flbc,b->flc',traces,mix[e])
            current = p*gain[e]
            drive = (af.reshape(-1,20) @ current.T).reshape(F,-1,M)
            k = np.abs(drive).argmax(1)[f,j]
            peak = drive[f,k,j]
            tau = np.exp(t[f])
            u = tau / (tau + widths[e,j])
            err = (np.log(y[e,f,j]*abs(peak)) - r[f] - np.log1p(tau/widths[e,j]) - bias[e,j])
            w = 1/(1+(err/scale)**2) if step < 13 else 1/(1+(err/.128)**6)
            # Log threshold Jacobian at each active node, direct pose
            # coordinates and log channel efficiencies.
            panel = traces[f,k]
            J = -np.column_stack((np.einsum('ibc,ic->ib',panel,current[j]),
                                  af[f,k]*current[j]))/peak[:,None]
            jw = J*w[:,None]
            normal[cols,cols] += J.T @ jw
            rhs[cols] += jw.T @ err
            # Accumulate sparse incidence blocks by fiber and sweep.
            ix = fi[f]
            frows, brows = rows[e]
            for indices, val in ((fi,w),(fi+F,w*u)):
                normal[indices,fi] += np.bincount(f,val,minlength=F)
                normal[indices,fi+F] += np.bincount(f,val*u,minlength=F)
                normal[indices,cols] += frows @ (J*val[:,None])
                rhs[indices] += np.bincount(f,val*err,minlength=F)
            b = a+24+j
            normal[b,ix] = w
            normal[b,ix+F] = w*u
            B = slice(a+24,a+block)
            normal[B,cols] += brows @ jw
            normal[B,B] += 50
            lam = max(.09, 38*.57**step)
            normal[B,B] += np.diag(np.bincount(j,w,minlength=M)+lam)
            rhs[B] += np.bincount(j,w*err,minlength=M)-lam*bias[e]
            # Stabilize null directions and initially uncertain contacts.
            normal[a:a+4,a:a+4] += 1e3
            G = slice(a+4,a+24)
            normal[G,G] += 10*np.outer(gain[e],gain[e])
            damp = max(.04, 3*.45**step)
            normal[cols,cols] += np.eye(24)*damp
            rhs[G] -= .021*np.log(gain[e])
        for idx, var, prior, alpha in ((fi,r,base,.035),(fi+F,t,center,.042)):
            normal[idx,idx] += alpha
            rhs[idx] -= alpha*(var-prior)
        # Complete the off-diagonal blocks (the two-parameter fiber
        # blocks were already filled symmetrically).
        normal[E*block:,:E*block] += normal[:E*block,E*block:].T
        for e in range(E):
            a = e*block
            normal[a:a+24,a+24:a+block] = normal[a+24:a+block,a:a+24].T
        normal[:E*block,E*block:] = normal[E*block:,:E*block].T
        delta = solve(normal,rhs,assume_a='pos',check_finite=False)
        rate = .8 if step<5 else .97
        r += rate*delta[fi]
        t += rate*np.clip(delta[fi+F],-1,1)
        for e in range(E):
            v = rate*delta[e*block:(e+1)*block]
            m = mix[e]+v[:4]
            ordered = np.sort(m)[::-1]
            mix[e] = np.maximum(0,m-np.max((ordered.cumsum()-1)/np.arange(1,5)))
            gain[e] *= np.exp(np.clip(v[4:24],-.48,.48))
            gain[e] /= gain[e].mean()
            bias[e] += v[24:]
            bias[e] -= bias[e].mean()
    return mix, gain, (r,t,bias)
