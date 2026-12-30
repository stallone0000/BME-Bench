"""Biventricular tetrahedral cardiac geometry, orthotropic fibers, endocardial layers, and scar/BZ indexing."""

import numpy as np

from cardiac_dt.simulation.utils import (
    ENDO_FAST_MAX_AB_CUT_THRESHOLD,
    LV_DENSE_AB_CUT_THRESHOLD,
    get_nan_value,
)


def calculate_centre(array_xyz, array_index):
    return np.mean(array_xyz[array_index, :], axis=1)


def correct_and_normalise_ortho_fibre(fibre, sheet, normal):
    """Ensure every node carries a right-handed orthonormal (fibre, sheet, normal) frame."""
    f = np.asarray(fibre, dtype=np.float64).copy()
    s = np.asarray(sheet, dtype=np.float64).copy()
    n = np.asarray(normal, dtype=np.float64).copy()

    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.where(f_norm > 1e-12, f / np.maximum(f_norm, 1e-12), np.array([[1.0, 0.0, 0.0]]))

    # Gram-Schmidt orthogonalization
    s = s - np.sum(s * f, axis=1, keepdims=True) * f
    s_norm = np.linalg.norm(s, axis=1, keepdims=True)
    fallback_s = np.cross(f, np.array([[0.0, 0.0, 1.0]]))
    fb_norm = np.linalg.norm(fallback_s, axis=1, keepdims=True)
    fallback_s = np.where(fb_norm > 1e-6, fallback_s / np.maximum(fb_norm, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    s = np.where(s_norm > 1e-12, s / np.maximum(s_norm, 1e-12), fallback_s)

    n = np.cross(f, s)
    n_norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(n_norm, 1e-12)
    return f, s, n


class EikonalGeometry_withScar:
    """Biventricular tetrahedral cardiac geometry with ventricular coordinates, orthotropic fibers, and MI masks."""

    def __init__(self, mesh_dict, verbose=False):
        self.verbose = verbose
        self.node_xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
        self.tetra = np.asarray(mesh_dict["tetra"], dtype=np.int32)
        self.electrode_xyz = np.asarray(mesh_dict["electrodes"], dtype=np.float64)
        self.node_lvendo = np.asarray(mesh_dict["lvendo"], dtype=np.int32)
        self.node_rvendo = np.asarray(mesh_dict["rvendo"], dtype=np.int32)
        self.root_nodes = np.asarray(mesh_dict["root_nodes"], dtype=np.int32)
        self.root_dists = np.asarray(mesh_dict["root_dists"], dtype=np.float64)
        self.aha = np.asarray(mesh_dict["aha"], dtype=np.int32)

        self.node_vc = {
            "ab_cut": np.asarray(mesh_dict["ab_cut"], dtype=np.float64),
            "rt": np.asarray(mesh_dict["rt"], dtype=np.float64),
            "tm": np.asarray(mesh_dict["tm"], dtype=np.float64),
            "tv": np.asarray(mesh_dict["tv"], dtype=np.float64),
            "aprt": np.asarray(mesh_dict["aprt"], dtype=np.float64),
            "rvlv": np.asarray(mesh_dict["rvlv"], dtype=np.float64),
        }

        f, s, n = correct_and_normalise_ortho_fibre(
            mesh_dict["fibre"], mesh_dict["sheet"], mesh_dict["normal"]
        )
        self.normalised_node_fibre_fibre = f
        self.normalised_node_fibre_sheet = s
        self.normalised_node_fibre_normal = n
        self.normalised_node_fibre_sheet_normal = np.stack([f, s, n], axis=2)

        self.tetra_centre = calculate_centre(self.node_xyz, self.tetra)
        self.node_celltype = np.zeros(self.node_xyz.shape[0], dtype=np.int32)

        # Build sorted unique undirected edge list from tetrahedra
        edge_blocks = [
            np.sort(self.tetra[:, [a, b]], axis=1)
            for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        ]
        self.edge = np.unique(np.vstack(edge_blocks), axis=0).astype(np.int32)
        self.edge_vec = self.node_xyz[self.edge[:, 0], :] - self.node_xyz[self.edge[:, 1], :]
        self.unfolded_edge = np.concatenate((self.edge, np.flip(self.edge, axis=1)), axis=0).astype(np.int32)
        self.edge_fibre_sheet_normal = self.normalised_node_fibre_sheet_normal[self.edge[:, 0], :, :]

        # Build dense/sparse endocardial layer flags
        n_nodes = self.node_xyz.shape[0]
        is_endo_node = np.zeros(n_nodes, dtype=bool)
        is_endo_node[self.node_lvendo] = True
        is_endo_node[self.node_rvendo] = True
        ab_mid = 0.5 * (self.node_vc["ab_cut"][self.edge[:, 0]] + self.node_vc["ab_cut"][self.edge[:, 1]])
        both_endo = is_endo_node[self.edge[:, 0]] & is_endo_node[self.edge[:, 1]]
        self.is_dense_endocardial = both_endo & (ab_mid <= LV_DENSE_AB_CUT_THRESHOLD)
        self.is_sparse_endocardial = both_endo & (ab_mid > LV_DENSE_AB_CUT_THRESHOLD) & (ab_mid <= ENDO_FAST_MAX_AB_CUT_THRESHOLD)

        self._build_adjacencies()

        # Pathology masks (0=Healthy, 1=Scar Core, 2=Border Zone)
        self.node_scar_mask = np.zeros(n_nodes, dtype=np.int32)
        self.scarNodesIndexes = np.array([], dtype=np.int32)
        self.bzNodesIndexes = np.array([], dtype=np.int32)
        self.isScar_BZ = np.zeros(self.edge.shape[0], dtype=np.int32)

    def _build_adjacencies(self):
        n_nodes = self.node_xyz.shape[0]
        adj_lists = [[] for _ in range(n_nodes)]
        for unfolded_i in range(self.unfolded_edge.shape[0]):
            adj_lists[int(self.unfolded_edge[unfolded_i, 0])].append(unfolded_i)
        max_deg = max((len(lst) for lst in adj_lists), default=1)
        mat = np.full((n_nodes, max_deg), get_nan_value(), dtype=np.int32)
        for i, lst in enumerate(adj_lists):
            mat[i, : len(lst)] = lst
        self.neighbours = mat

    def set_scar_mask(self, scar_mask):
        """Assign node-wise pathology labels (0=Healthy, 1=Scar Core, 2=Border Zone)."""
        mask = np.asarray(scar_mask, dtype=np.int32).reshape(-1)
        if mask.shape[0] != self.node_xyz.shape[0]:
            raise ValueError(f"Expected scar_mask of length {self.node_xyz.shape[0]}, got {mask.shape[0]}")
        self.node_scar_mask = mask.copy()
        self.scarNodesIndexes = np.where(mask == 1)[0].astype(np.int32)
        self.bzNodesIndexes = np.where(mask == 2)[0].astype(np.int32)

        # Legacy edge classification: marks an edge only if BOTH endpoints share the exact same label.
        is_scar = np.all(np.isin(self.edge, self.scarNodesIndexes), axis=1) if self.scarNodesIndexes.size > 0 else np.zeros(self.edge.shape[0], dtype=bool)
        is_bz = np.all(np.isin(self.edge, self.bzNodesIndexes), axis=1) if self.bzNodesIndexes.size > 0 else np.zeros(self.edge.shape[0], dtype=bool)
        self.isScar_BZ = is_scar.astype(np.int32) + 2 * is_bz.astype(np.int32)

    def get_node_xyz(self):
        return self.node_xyz

    def get_tetra(self):
        return self.tetra

    def get_tetra_centre(self):
        return self.tetra_centre

    def get_electrode_xyz(self):
        return self.electrode_xyz

    def get_node_vc(self):
        return self.node_vc

    def get_node_celltype(self):
        return self.node_celltype

    def get_candidate_root_node_index(self):
        return self.root_nodes

    def get_candidate_root_node_time(self, purkinje_speed):
        return self.root_dists / float(purkinje_speed)
