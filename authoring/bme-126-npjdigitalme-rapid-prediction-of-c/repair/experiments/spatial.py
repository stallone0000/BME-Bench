from pathlib import Path
p=Path('solution/fit.inc')
s=Path('original').read_text() if Path('original').exists() else Path('../../authoring/'+Path.cwd().name+'/repair/original').read_text()
s=s.replace('    polarity = None','''    # Smooth registration drift plus independent contact noise.
    points = wave.c['xyz'][wave.c['contacts']]
    dist2 = ((points[:, None] - points)**2).sum(2)
    precision = np.linalg.inv(.7*np.exp(-dist2/200) + .3*np.eye(len(points)))
    polarity = None''').replace('        H = A.T','''        rhs = np.column_stack((v,(w*y).sum(1)))
        if scale <= .9:
            K = np.diag(w.sum(1)) + prior*precision
            correction = np.linalg.solve(K, rhs)
        else:
            correction = rhs/S[:,None]
        H = A.T''').replace('v.T@(v/S[:,None])','v.T@correction[:,:6]').replace('v.T@((w*y).sum(1)/S)','v.T@correction[:,6]').replace('.5,.5])','.5,.5]+[.43]*4)').replace('scale/6','scale/5')
p.write_text(s)
