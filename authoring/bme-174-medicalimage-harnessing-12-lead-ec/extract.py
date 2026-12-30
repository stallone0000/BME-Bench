from pathlib import Path
import sys
root=Path(__file__).parent/'upstream-repo/src'
out=Path(sys.argv[1])
def block(name,a,b):
    lines=(root/(name+'.py')).read_text().splitlines()[a-1:b]
    return '\n'.join(s.split('#')[0].rstrip() for s in lines if s.split('#')[0].strip() and "warn('CHANGES" not in s and "meshVolume =" not in s and "tVolumes) / 6." not in s)+'\n'
(out/'geometry_functions.py').write_text('''"""Tetrahedral wall with prescribed local frames and arrival times."""
import math
import numpy as np
from scipy.sparse import csr_matrix


def get_nan_value():
    return -1


class SimulationGeometry:
    def __init__(self, case):
        self.xyz = case["xyz"]
        self.axes = case["axes"]
        self.vc = dict(zip(("ab", "tm", "tv", "pa"), case["vc"].T))
        i,j = np.triu_indices(4,1)
        self.edge = np.unique(np.sort(case["tet"][:,np.stack((i,j),axis=1)].reshape(-1,2)), axis=0)
        self.edge_vec = self.xyz[self.edge[:,1]] - self.xyz[self.edge[:,0]]
        self.unfolded_edge = np.vstack((self.edge, self.edge[:,::-1]))
        src, dst = self.unfolded_edge.T
        n = len(self.xyz)
        degree = np.bincount(src, minlength=n)
        self.neighbours = np.full((n, degree.max()), -1, dtype=int)
        row, col = np.where(np.arange(degree.max()) < degree[:,None])
        self.neighbours[row,col] = np.argsort(src, kind="stable")
        self.precompute_spatial_smoothing_using_adjacentcies_orthotropic_fibres(
            *case["speed"], case["ghost"].item())
        self.S = csr_matrix((np.concatenate(self.node_neighbour_distance_weights),
                             np.column_stack((dst[self.neighbours],np.arange(n)))[
                                 np.arange(degree.max()+1) < (degree+1)[:,None]],
                             np.r_[0,np.cumsum(degree+1)]), shape=(n,n))
        # Self follows the last valid neighbour in each row.
        self.S.indices[self.S.indptr[1:]-1] = np.arange(n)

    def get_node_vc(self):
        return self.vc

    def get_node_xyz(self):
        return self.xyz

    def get_edge(self):
        return self.edge

    def get_node_normalised_fibre_fibre(self):
        return self.axes[:,0]

    def get_node_normalised_fibre_sheet(self):
        return self.axes[:,1]

    def get_node_normalised_fibre_normal(self):
        return self.axes[:,2]

'''+block('geometry_functions',689,734))
(out/'electrophysiology_functions.py').write_text('''"""Spatial duration template and inverse model."""
from warnings import warn
import numpy as np


class ElectrophysiologyAPDmap:
    def __init__(self, geometry):
        self.propagation_model = geometry
        self.apd_min_name, self.apd_max_name = "lo", "hi"
        self.parameter_name_list_in_order = ["lo", "hi", "ab", "tm", "tv", "pa"]

'''+block('electrophysiology_functions',271,298)+'''
    def fit(self, case, nominal, ecg):
        """Return baseline and response arrays, each shape (N,)."""
        raise NotImplementedError
''')
(out/'ecg_functions.py').write_text('''"""Electrode geometry and eight independent ECG channels."""
import numpy as np


class PseudoEcgTetFromVM:
    def __init__(self, case, geometry):
        self.geometry = geometry
        self.tetra = case["tet"]
        self.__calculate_pseudo_ecg_dxyz_dr(
            case["xyz"], case["xyz"][self.tetra].mean(axis=1), case["electrode"])

'''+block('ecg_functions',1022,1076)+'''
    def predict(self, case, baseline, response):
        """Return calibrated clean signals of shape (B,8,T)."""
        raise NotImplementedError
''')
