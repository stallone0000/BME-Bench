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
        table = case["table"]
        lat = case["lat"]
        level = case["level"]
        t_grid = case["time"]
        scale = float(case["scale"].item())
        N = len(baseline)
        tet = self.tetra
        lead_mat = np.zeros((8, 10), dtype=np.float64)
        lead_mat[0, 0] = 1.0; lead_mat[0, 1] = -1.0
        lead_mat[1, 2] = 1.0; lead_mat[1, 1] = -1.0
        for k in range(6):
            lead_mat[2 + k, 4 + k] = 1.0
            lead_mat[2 + k, 0:3] = -1.0 / 3.0
        w = np.einsum("kec,eca->kea", self.dr, self.dxyz)
        wl = np.einsum("lk,kea->lea", lead_mat, w) * scale
        L = np.zeros((8, N), dtype=np.float64)
        for a in range(3):
            np.add.at(L, (slice(None), tet[:, a]), wl[:, :, a])
        np.add.at(L, (slice(None), tet[:, 3]), -wl.sum(axis=2))

        smooth_times = np.arange(100, 441, 20, dtype=np.int64)
        counts = np.array([int(np.sum(smooth_times <= t)) for t in t_grid], dtype=np.int64)
        uniq_k = np.unique(counts)
        max_k = int(uniq_k.max())
        ST = self.geometry.S.T.tocsr()
        H_by_k = {}
        cur = L.T.copy()
        for k in range(max_k + 1):
            if k in uniq_k:
                H_by_k[k] = cur.T.copy()
            if k < max_k:
                cur = ST @ cur
        H_stack = np.stack([H_by_k[int(k)] for k in counts], axis=0)

        B = len(level)
        T = len(t_grid)
        Y = np.zeros((B, 8, T), dtype=np.float64)
        for b in range(B):
            apd = baseline + level[b] * response
            x = (apd - 150.0) / 3.0
            j0 = np.minimum(np.floor(x).astype(np.int64), 99)
            wf = x - j0
            ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
            V = (1.0 - wf[:, None]) * table[j0[:, None], ages] + wf[:, None] * table[j0[:, None] + 1, ages]
            Y[b] = np.einsum("tln,nt->lt", H_stack, V)
        return Y.astype(np.float64)
