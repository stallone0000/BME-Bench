    def encode_views(self, spec, views):
        stats = np.zeros((len(views), 512))
        # Only the linear part of the likelihood depends on the record.
        for rows, _, X, Y in designs(spec, views):
            stats[rows, :64] = (Y.T @ X.transpose(1,0,2).reshape(len(Y),64))
        return stats


def designs(spec, views=None):
    """Joint neural and artifact design before the polarity relay."""
    basis = np.einsum('ckd,kt->ctd',spec['B'],spec['basis'])
    neural = (spec['mix'] @ basis.reshape(8,-1)).reshape(4,3,8,200,12)
    for pat in np.unique(spec['pattern']):
        rows = np.flatnonzero(spec['pattern']==pat)
        v,c,i = np.nonzero(spec['masks'][pat])
        if not len(i):
            continue
        gap = i - np.roll(i,1)
        reset = (v!=np.roll(v,1)) | (c!=np.roll(c,1))
        reset[0] = True
        corr = np.where(reset, 0., spec['rho'][v,c]**np.maximum(gap,1))
        inv = 1/(spec['sigma'][v,c]*np.sqrt(1-corr**2))

        def white(x):
            return (x - corr[:,None]*np.roll(x,1,axis=-2))*inv[:,None]

        time = i - spec['delay'][:,v]
        X = neural[np.arange(4)[:,None],v,c,time.clip(0,199)]
        X *= (spec['gain'][v]*((time>=0)&(time<200)))[...,None]
        A = spec['artifact'][v,c,i] @ spec['color']
        X = white(np.concatenate([X,A],axis=2))
        yield rows, pat, X, None if views is None else white(views[rows][:,v,c,i].T)
