"""Motion-only reconstruction without the independent surface observations."""
import numpy as np
from model.networks import feasible, poly


class MeshOperations:
    def refine(self, xyz, faces, labels, lifted, normal, distance, weight, slab):
        n = len(xyz) - 3*len(faces)//8
        H = poly(xyz,4)
        Y = lifted[:,:n].transpose(1,0,2).reshape(n,-1)
        fit = np.linalg.lstsq(H[:n],Y,rcond=None)[0]
        prior = (H@fit).reshape(len(xyz),-1,3).transpose(1,0,2)
        return feasible(xyz,faces,prior)-lifted
