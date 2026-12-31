import numpy as np
from types import SimpleNamespace

def scan(phi, P, flair, core, pet, valid, sigma):
    xyz = np.moveaxis(np.indices(phi.shape), 0, -1)
    xyz = 2.5 * (xyz - (np.array(phi.shape)-1)/2)
    return SimpleNamespace(phi=phi, P=P, flair=flair, core=core, pet=pet,
        valid=valid, sigma=float(sigma), xyz=xyz, L=1., DW=1., RHO=1.,
        phi_dat=phi.reshape(-1,1), u1_dat=flair.reshape(-1,1),
        u2_dat=core.reshape(-1,1), pet_dat=pet.reshape(-1,1),
        petseg_dat=(valid & (pet>0)).reshape(-1,1))
