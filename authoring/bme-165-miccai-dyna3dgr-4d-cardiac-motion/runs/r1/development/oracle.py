from pathlib import Path
p=Path("motion.py")
s=p.read_text()
s=s.replace('    prior = np.zeros((T,T))','''    # Local wall coordinates separate shortening, thickening and twist.
    axis = B[:,:,2].mean(0)
    axis /= np.linalg.norm(axis)
    loc = nodes-nodes.mean(0)
    height = loc@axis
    er = loc-height[:,None]*axis
    er /= np.linalg.norm(er,axis=1)[:,None]
    frame = np.stack([er,np.cross(axis,er),np.tile(axis,(M,1))],axis=1)
    h = height/max(np.ptp(height)*.5,1.)
    trend = np.stack([np.ones(M), h, h*h],axis=1)
    smooth_kernel = np.exp(-dist/650)+.035*np.eye(M)
    mat = np.linalg.inv(smooth_kernel + 20*trend@trend.T)
    tensile = np.linalg.inv(smooth_kernel + 10 + 2*er@er.T)
    prior = np.zeros((2,T,T))
    ready = False''')
s=s[:s.index('        centered =')]+'''        nonlocal ready
        ready = True
        for k,u in enumerate([proj@z[:,:,:3],z[:,:,3:]]):
            U,sv,_ = np.linalg.svd(u.reshape(T,-1),full_matrices=False)
            # Allow a secondary coherent mode for delayed territories.
            scale = [1.,.05][k]
            r = np.clip((sv[1]/scale-.5)/2.,0,1)
            prior[k] = np.eye(T)-np.outer(U[:,0],U[:,0])-.98*r*np.outer(U[:,1],U[:,1])

'''+s[s.index('    def correct_ghosts'):]
s=s.replace('eig+.06','eig+.16')
s=s.replace('        den = np.sqrt(1+(residual/delta)**2)','''        den = np.sqrt(1+(residual/delta)**2)''')
s=s.replace('        gb =','''        if ready:
            # A bounded influence function rejects impulses in the final fit.
            ratio = (residual/(5*sigma))**2
            loss = .5*(5*sigma)**2*np.sum(ratio/(1+ratio))
            v = residual/(1+ratio)**2
        gb =''')
s=s[:s.index('        shape_res =')]+'''        if ready:
            relative = proj@d
            local = np.einsum('mij,tmj->tmi',frame,relative)
            # Quadratic form on the wall, with extra shrinkage outside
            # the data-supported subspace and a free respiratory offset.
            penalty = (mat@local)*np.array([1.8,12.,6.])
            small = np.einsum('ij,jmk->imk',prior[0],local)
            penalty += small*np.array([130.,550.,280.])
            penalty += (mat@small)*np.array([16.,90.,55.])
            rg[:,:,:3] += proj@np.einsum('mij,tmi->tmj',frame,penalty)
            rg[:,:,3:] += (tensile@z[:,:,3:])*[1400.,11000.]
            rg[:,:,3:] += np.einsum('ij,jmk->imk',prior[1],z[:,:,3:])*[45000.,110000.]
'''+s[s.index('        ra ='):]
s=s.replace('(.09,12,42),(2*sigma,2.,60),(1.7*sigma,1.,60),(1.7*sigma,1.,48)','(.09,12,43),(2*sigma,2.,58),(1.7*sigma,1.,72),(1.7*sigma,1.,68)')
p.write_text(s)
