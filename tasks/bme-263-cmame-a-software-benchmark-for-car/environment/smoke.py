import numpy as np
from solid_kinematics_constitutive import kinematics

if __name__ == '__main__':
    g = np.zeros((1, 8, 3, 3))
    z = np.zeros((1, 8, 3))
    w = np.array([0.45])
    mesh = kinematics()
    p = mesh.identify(g, g, w, .005, z)
    assert p.shape == (1, 9) and np.isfinite(p).all()
    y = mesh.material(g, g).response(p, w, .005)
    assert y.shape == z.shape and np.isfinite(y).all()
    print('Interface OK')
