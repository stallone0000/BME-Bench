import sys
from pathlib import Path
p=Path(sys.argv[1])/'solution/estimate.py'
s=p.read_text().replace('    cost = np.zeros((b,n,n))','''    cost = np.zeros((b,n,n))
    # Fit the correlated artifact coefficients jointly over all zones.
    k = modes.shape[1]
    normal = np.broadcast_to(np.diag(1/lam[keep]),(b*n,k,k)).copy()
    cross = np.zeros((b,n,n,k))''')
s=s[:s.index('        A,B = [a.reshape')] + '''        prec = 1/np.maximum(.05,var)
        normal += prec[:,None,None]*(M.T@M)
        L,R = [a[:,idx].reshape(b,n,-1) for a in (x,y)]
        cross += ((L@M)[:,None,:,:]-(R@M)[:,:,None,:])*prec.reshape(b,n,1,1)
        cost += ((L*L).sum(2)[:,None,:]-2*R@L.transpose(0,2,1))*prec.reshape(b,n,1)
    inv = np.linalg.inv(normal).reshape(b,n,k,k)
    cost -= (cross*(cross@inv)).sum(3)
    return -.5*cost
''' + s[s.index('\ndef marker'):]
p.write_text(s)
