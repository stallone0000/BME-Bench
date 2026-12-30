"""Electrode geometry and eight independent ECG channels."""
import numpy as np


class PseudoEcgTetFromVM:
    def __init__(self, case, geometry):
        self.geometry = geometry
        self.tetra = case["tet"]
        self.__calculate_pseudo_ecg_dxyz_dr(
            case["xyz"], case["xyz"][self.tetra].mean(axis=1), case["electrode"])

    def __calculate_pseudo_ecg_dxyz_dr(self, nodes_xyz, tetrahedron_centre, electrode_positions):
        tetra_per_node = [[] for i in range(0, nodes_xyz.shape[0], 1)]
        for tetra_i in range(0, self.tetra.shape[0], 1):
            tetra_per_node[self.tetra[tetra_i, 0]].append(tetra_i)
            tetra_per_node[self.tetra[tetra_i, 1]].append(tetra_i)
            tetra_per_node[self.tetra[tetra_i, 2]].append(tetra_i)
            tetra_per_node[self.tetra[tetra_i, 3]].append(tetra_i)
        self.tetra_per_node = [np.array(n) for n in tetra_per_node]
        D = nodes_xyz[self.tetra[:, 3], :]
        A = nodes_xyz[self.tetra[:, 0], :] - D
        B = nodes_xyz[self.tetra[:, 1], :] - D
        C = nodes_xyz[self.tetra[:, 2], :] - D
        D = None
        tVolumes = np.reshape(
            np.abs(np.matmul(np.moveaxis(A[:, :, np.newaxis], 1, -1), (np.cross(B, C)[:, :, np.newaxis]))),
            self.tetra.shape[0])
        tVolumes = tVolumes / np.sum(tVolumes)
        Mg = np.stack((A, B, C), axis=-1)
        A = None
        B = None
        C = None
        G_pseudo = np.zeros(Mg.shape)
        for i in range(Mg.shape[0]):
            G_pseudo[i, :, :] = np.linalg.inv(Mg[i, :, :])
        G_pseudo = np.moveaxis(G_pseudo, 1, 2)
        Mg = None
        r = np.moveaxis(np.reshape(np.repeat(tetrahedron_centre, electrode_positions.shape[0], axis=1),
                                   (tetrahedron_centre.shape[0],
                                    tetrahedron_centre.shape[1], electrode_positions.shape[0])), 1,
                        -1) - electrode_positions
        d_r = np.moveaxis(np.multiply(
            np.moveaxis(r, [0, 1], [-1, -2]),
            np.multiply(np.moveaxis(np.sqrt(np.sum(r ** 2, axis=2)) ** (-3), 0, 1), tVolumes)), 0, -1)
        tVolumes = None
        self.dxyz = G_pseudo
        self.dr = d_r

    def predict(self, case, baseline, response):
        """Return calibrated clean signals of shape (B,8,T)."""
        raise NotImplementedError
