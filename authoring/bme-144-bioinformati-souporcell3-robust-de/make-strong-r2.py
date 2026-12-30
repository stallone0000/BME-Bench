from pathlib import Path
p=Path('a-controls/strong_competent_baseline')
r=Path('r1-archive/task/solution')
for f in ('cluster.py','solve.sh'):
    (p/f).write_bytes((r/f).read_bytes())
s=(r/'consensus.py').read_text().replace('import numpy as np','import numpy as np\nfrom scipy.optimize import linear_sum_assignment')
s=s[:s.index('    # Singlet and doublet errors')]+'''    # Match the sublibraries by joint event support. The marginal for
    # either library alone is symmetric under exchange of contributors.
    sing,both,_ = classify()
    events = np.column_stack((sing.reshape(m,2,k).sum(1),both))
    base = np.r_[np.full(k,(1-prior)/k),np.full(n,prior/n)]
    linked = events.copy()
    for group in range(0,m,10):
        left = events[group:group+5]
        right = events[group+5:group+10]
        evidence = (left/base) @ right.T
        x,y = linear_sum_assignment(-np.log(evidence+1e-50))
        joint = left[x] * right[y] / base
        joint /= np.maximum(joint.sum(1,keepdims=True),1e-50)
        linked[group+x] = linked[group+5+y] = joint
    # Hedge against a wrong barcode link using both single-view estimates.
    prob = .90*linked + .10*events + 1e-7
    prob /= prob.sum(1,keepdims=True)
    return np.clip(post[:,:,1].astype(float)*.5+post[:,:,2],0,1),prob
'''
(p/'consensus.py').write_text(s)
