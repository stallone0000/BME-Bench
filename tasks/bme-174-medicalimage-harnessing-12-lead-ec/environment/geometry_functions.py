"""Tetrahedral wall with prescribed local frames and arrival times."""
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

    def precompute_spatial_smoothing_using_adjacentcies_orthotropic_fibres(self, fibre_speed, sheet_speed, normal_speed,
                                                                           ghost_distance_to_self):
        self.node_neighbour_distance_weights = []
        for node_i in range(0, self.get_node_xyz().shape[0], 1):
            node_unfolded_edge_meta_indexes = self.neighbours[node_i,
                                              :] != get_nan_value()
            node_unfolded_edge_indexes = self.neighbours[node_i, node_unfolded_edge_meta_indexes]
            node_edge_indexes = node_unfolded_edge_indexes % self.get_edge().shape[0]
            normalised_fibre_fibre_vector = self.get_node_normalised_fibre_fibre()[node_i, :]
            normalised_fibre_sheet_vector = self.get_node_normalised_fibre_sheet()[node_i, :]
            normalised_fibre_normal_vector = self.get_node_normalised_fibre_normal()[node_i, :]
            edge_vector_list = self.edge_vec[node_edge_indexes, :]
            neighbour_distances_weighted = np.zeros((edge_vector_list.shape[0]))
            max_speed = np.amax([fibre_speed, sheet_speed, normal_speed])
            for edge_i in range(edge_vector_list.shape[0]):
                neighbour_distances_weighted[edge_i] = math.sqrt(
                    (np.dot(edge_vector_list[edge_i, :], normalised_fibre_fibre_vector) * max_speed / fibre_speed) ** 2
                    + (np.dot(edge_vector_list[edge_i, :], normalised_fibre_sheet_vector) * max_speed / sheet_speed) ** 2
                    + (np.dot(edge_vector_list[edge_i, :], normalised_fibre_normal_vector) * max_speed / normal_speed) ** 2)
            neighbour_distances = np.concatenate((neighbour_distances_weighted,
                                                  np.asarray([ghost_distance_to_self])), axis=0)
            neighbour_inverse_distances = 1. / neighbour_distances
            neighbour_distance_weights = neighbour_inverse_distances / np.sum(
                neighbour_inverse_distances)
            self.node_neighbour_distance_weights.append(neighbour_distance_weights)
