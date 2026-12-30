"""Reconstruct and check the full-physics nonparametric control from the same acquisition operators."""
from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'runs/r2/v1.py').read_text()
start=s.index('    def motion(x):')
end=s.index('    def half_rows',start)
s=s[:start]+'''    # Regularized frame-wise degrees of freedom. Fit all pulses, both
    # pools, all receiver nuisance terms, geometry and contrast jointly.
    dist = np.sum((c['nodes'][:,None]-c['nodes'][None])**2,axis=2)
    space = np.linalg.inv(np.exp(-dist/350.)+.06*np.eye(M))
    D = np.diff(np.diff(np.eye(T),axis=0)*(.14/np.diff(t))[:,None],axis=0)
    temporal = D.T@D

    def motion(x):
        z = np.zeros((T,M,5))
        z[1:] = (L@x.reshape(T-1,M,5))*units
        def pull(v):
            return ((L.T@v[1:])*units).ravel()
        rg = (space@z)*[.42,.22,.22,110.,260.]
        rg += np.einsum('ij,jmk->imk',temporal,z)*[1.,.65,.65,250.,370.]
        rg *= sigma**2
        return z,pull,.5*(rg*z).sum(),pull(rg)

'''+s[end:]
s=s.replace('[(None,None)]*(5*M)+[(-.04/.027,.1/.027)]*M+[(None,None)]*((T-1)*3)','[(None,None)]*((T-1)*M*5)').replace('(.053,38),(.018,48),(sigma,103)','(.053,51),(.018,68),(sigma,158)')
assert s == (root/'a-controls/strong_competent_baseline/motion.py').read_text()
