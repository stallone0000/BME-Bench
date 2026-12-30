from pathlib import Path
p=Path('solution/consensus.py')
s=Path('../../authoring/'+Path.cwd().name+'/r1-archive/task/solution/consensus.py').read_text()
s=s.replace('import numpy as np','from itertools import permutations\nimport numpy as np')
s=s.replace('pair = np.zeros((m,2,k,k))','pair = np.zeros((m,2,k,2,k))')
s=s.replace('best[:,None]-12','best[:,None]-13')
s=s.replace('.reshape(-1,2,k).sum(1)','.reshape(-1,2,k)')
s=s[:s.index('        diag = np.arange(k)')]+'''        for donor in range(k):
            pair[:,:,donor,:,donor] = 0
        return np.exp(single-best[:,None]), pair.reshape(m,2*k,2*k)

    def link(single, pair, odds):
        # Assignment weights integrate a shared event across the two libraries.
        # Swapping the ordered state/donor axes makes the second view comparable.
        scale = np.sqrt(odds / (4*(k-1)))
        u = np.column_stack((single, pair.reshape(m,-1)*scale))
        u = u.reshape(-1,10,u.shape[-1])
        left = u[:,:5]
        right = u[:,5:].copy()
        right[:,:,2*k:] = right[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        compat = np.maximum(left @ right.swapaxes(1,2), 1e-250)
        perms = np.array(list(permutations(range(5))))
        # Exact marginal of each edge over all perfect matchings.
        scores = np.log(compat)[:,np.arange(5),perms].sum(2)
        weight = softmax(scores,axis=1)
        edge = (weight @ np.eye(5)[perms].reshape(120,25)).reshape(-1,5,5)
        factor = edge/compat
        a = left * (factor @ right)
        b2 = right * (factor.swapaxes(1,2) @ left)
        b2[:,:,2*k:] = b2[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        joint = np.concatenate((a,b2),axis=1).reshape(m,-1)
        joint /= np.maximum(joint.sum(1,keepdims=True), 1e-250)
        return joint[:,:2*k],joint[:,2*k:].reshape(m,2,k,2,k)

    odds = prior/(1-prior)
    sing,pairs = link(*classify(), odds)
    update(sing, pairs.sum((3,4)))
    sing,pairs = link(*classify(), np.sqrt(odds*.28/.72))
    oriented = pairs.sum((1,3))
    both = oriented[:,i,j]+oriented[:,j,i]
    prob = np.column_stack((sing.reshape(m,2,k).sum(1),both))
    prob = (prob+1e-7)/(prob.sum(1,keepdims=True)+prob.shape[1]*1e-7)
    return np.clip(post[:,:,1].astype(float)*.5+post[:,:,2],0,1),prob
'''
p.write_text(s)
