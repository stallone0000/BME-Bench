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
        """Bypass upstream self.dr/self.dxyz/self.geometry.S by recomputing raw from case dict."""
        xyz = case["xyz"]
        tet = case["tet"]
        elec = case["electrode"]
        table = case["table"]
        lat = case["lat"]
        level = case["level"]
        t_grid = case["time"]
        scale = float(case["scale"].item())
        # Recompute gradients and solid angles directly from raw case, ignoring self.dxyz, self.dr, self.geometry.S!
        D3 = xyz[tet[:, 3]]
        A = xyz[tet[:, 0]] - D3
        B_ = xyz[tet[:, 1]] - D3
        C = xyz[tet[:, 2]] - D3
        vols = np.abs(np.einsum("ij,ij->i", A, np.cross(B_, C)))
        vols /= vols.sum()
        Mg = np.stack((A, B_, C), axis=-1)
        dxyz = np.transpose(np.linalg.inv(Mg), (0, 2, 1))
        tc = xyz[tet].mean(axis=1)
        r = tc[:, None, :] - elec[None, :, :]
        dr = (r * (np.sum(r ** 2, axis=2, keepdims=True) ** (-1.5)) * vols[:, None, None]).transpose(1, 0, 2)
        Y = np.zeros((len(level), 8, len(t_grid)), dtype=np.float64)
        for b in range(len(level)):
            apd = baseline + level[b] * response
            x = (apd - 150.0) / 3.0
            j0 = np.minimum(np.floor(x).astype(np.int64), 99)
            wf = x - j0
            ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
            V = (1.0 - wf[:, None]) * table[j0[:, None], ages] + wf[:, None] * table[j0[:, None] + 1, ages]
            for ti in range(len(t_grid)):
                v = V[:, ti]  # deliberately skips self.geometry.S smoothing too!
                dV = v[tet[:, :3]] - v[tet[:, 3:4]]
                g = np.einsum("eij,ej->ei", dxyz, dV)
                p = np.einsum("kec,ec->k", dr, g)
                wct = (p[0] + p[1] + p[2]) / 3.0
                Y[b, 0, ti] = (p[0] - p[1]) * scale
                Y[b, 1, ti] = (p[2] - p[1]) * scale
                Y[b, 2:, ti] = (p[4:10] - wct) * scale
        return Y
