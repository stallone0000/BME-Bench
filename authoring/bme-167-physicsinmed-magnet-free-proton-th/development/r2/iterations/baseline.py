from pathlib import Path
base=Path('a-controls/strong_competent_baseline.inc')
ref=(Path('../../tasks')/Path.cwd().name/'solution/fit.inc').read_text()
def cut(a,b):
    return ref[ref.index(a):ref.index(b)]
src=ref[:ref.index('        def improve')] + cut('        # A row','        def quantize') + cut('        def score','        donors,') + '''
        def allocate(state):
            # Minimum squared rounding error subject to every branch balance.
            _,ids,w = state
            q = np.rint(w*8).astype(int)
            for rows,total in zip(nodes,quotas(w)):
                gap = total-q[rows].sum()
                while gap:
                    d = int(np.sign(gap))
                    free = rows[q[rows]<20] if d>0 else rows[q[rows]>0]
                    j = free[(d*(w[free]*8-q[free])).argmax()]
                    q[j] += d
                    gap -= d
            return ids,q/8.

        def repair(plan):
            # Revisit gate and range with frozen thermal transmission,
            # re-evaluating exact heat and nonlinear score after each sweep.
            ids,w = plan
            ids = ids.copy()
            for _ in range(4):
                _,L = matrices(ids)
                z = w*np.exp(-(L@w))
                for i in rng.permutation(n):
                    cols = group[i]
                    if w[i]==0: continue
                    z[i] = 0.
                    c = rhs[cols]-gram[cols[:,None],ids]@z
                    pre = (L[i]@w)/beta[ids[i]]
                    y = w[i]*np.exp(-beta[cols]*pre*np.exp((times[ids[i]]-times[cols])/28000))
                    j = (y*(2*c-diag[cols]*y)).argmax()
                    ids[i],z[i] = cols[j],y[j]
                yield ids.copy(),w

        options = []
        for _ in range(6):
            state = finish(relax())
            plan = allocate(state)
            options.append(plan)
            options.extend(repair(plan))
        return min(options,key=lambda plan:evaluate(*plan))
'''
base.write_text(src)
