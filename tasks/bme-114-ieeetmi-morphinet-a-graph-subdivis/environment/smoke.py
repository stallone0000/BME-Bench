import numpy as np
from model.geometry import rest_mesh
from driver import run

x, labels, f, _, _, _ = rest_mesh()
shape = (7, f.max() + 1, 3)
a, b = run(dict(xyz=x, phase=np.zeros(shape), quality=np.ones(shape),
                basis=np.eye(3), period=np.full(3, 12.),
                normal=x / np.linalg.norm(x, axis=1, keepdims=True),
                distance=np.zeros((7, len(x))), weight=np.ones((7, len(x))),
                slab=np.floor(x[:, 2] / 9).astype(int)))
print('Interface OK', a.shape, b.shape)
