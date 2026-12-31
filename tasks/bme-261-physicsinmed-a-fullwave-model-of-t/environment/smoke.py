"""One small interface check. No accuracy assertion."""
import numpy as np
from relaxation_parameters import reconstruct

if __name__ == '__main__':
    example = [1.,1.] + [5.e4,2.e7,1.e4,1.e7]*4
    rows = np.array([[c,.5,1.,1.,1.,*example] for c in (1540.,1510.,1570.)])
    f = np.linspace(2e6,6e6,5)
    paths = np.array([[[2.,2.,0.,0.],[0.,0.,2.,2.]],
                      [[2.,0.,2.,0.],[0.,2.,0.,2.]]])
    y = np.zeros((2,2,5,2))
    u = reconstruct(rows,f,paths,y,np.ones_like(y))
    assert isinstance(u,np.ndarray) and u.dtype == np.float64 and u.shape == (4,2)
    assert np.isfinite(u).all() and (u>=0).all() and (u.sum(1)<=1+1e-12).all()
    print("Interface OK")
