"""Interface check on one blank scan."""
import numpy as np
from Dicoms_to_vtk import process

m = np.ones((2,12,12,5,20))
v = process(np.zeros(m.shape+(3,)),m,np.array([[300.,300.,400.],[800.,800.,2200.]]),
            np.array([2.,2.,3.75]),.04,6.,np.array([.7,.7,.5]))
assert isinstance(v,np.ndarray) and v.shape == m.shape[1:]+(3,)
assert v.dtype in (np.float32,np.float64) and np.isfinite(v).all()
print('interface OK')
