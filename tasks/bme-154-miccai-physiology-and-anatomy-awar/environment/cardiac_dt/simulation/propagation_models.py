"""Orthotropic tetrahedral Eikonal-Dijkstra cardiac electrical propagation model with scar/BZ remodeling."""

import math
import numpy as np

from cardiac_dt.simulation.utils import get_nan_value, insert_sorted


class ElectricalPropagation:
    def __init__(self, geometry, module_name="propagation_module", verbose=False):
        self.geometry = geometry
        self.module_name = module_name
        self.verbose = verbose

    def get_candidate_root_node_index(self):
        return self.geometry.get_candidate_root_node_index()

    def get_candidate_root_node_time(self, purkinje_speed):
        return self.geometry.get_candidate_root_node_time(purkinje_speed=purkinje_speed)

    def get_node_vc(self):
        return self.geometry.get_node_vc()

    def get_node_celltype(self):
        return self.geometry.get_node_celltype()


class EikonalDjikstraTet_withScar(ElectricalPropagation):
    """
    Orthotropic Eikonal-Dijkstra propagation model on a biventricular tetrahedral mesh.

    NOTE: This starter preserves legacy upstream edge-classification, single-endpoint fibre
    projection, slow Python Dijkstra priority-list insertion, and integer +1 LAT rounding.
    Refer to CONTRACT.md (Part A) for the exact target physical formulation and latency budget.
    """

    def __init__(
        self,
        geometry,
        scar_scale=0.10,
        border_zone_scale=0.50,
        module_name="propagation_module",
        verbose=False,
    ):
        super().__init__(geometry=geometry, module_name=module_name, verbose=verbose)
        self.scar_scale = float(scar_scale)
        self.border_zone_scale = float(border_zone_scale)

    def _compute_edge_costs(self, param_dict):
        fibre_speed = float(param_dict["fibre_speed"])
        sheet_speed = float(param_dict["sheet_speed"])
        normal_speed = float(param_dict["normal_speed"])
        endo_dense_speed = float(param_dict["endo_dense_speed"])
        endo_sparse_speed = float(param_dict["endo_sparse_speed"])
        purkinje_speed = float(param_dict["purkinje_speed"])

        root_node_indexes = self.get_candidate_root_node_index()
        root_node_times = self.get_candidate_root_node_time(purkinje_speed=purkinje_speed)

        n_edges = self.geometry.edge.shape[0]
        navigation_costs = np.empty(n_edges, dtype=np.float64)

        for index in range(n_edges):
            if self.geometry.is_dense_endocardial[index] or self.geometry.is_sparse_endocardial[index]:
                endo_speed = endo_dense_speed if self.geometry.is_dense_endocardial[index] else endo_sparse_speed
                if self.geometry.isScar_BZ[index] == 1:
                    endo_speed = endo_speed * self.scar_scale
                elif self.geometry.isScar_BZ[index] == 2:
                    endo_speed = endo_speed * self.border_zone_scale
                navigation_costs[index] = math.sqrt(
                    float(np.dot(self.geometry.edge_vec[index, :], self.geometry.edge_vec[index, :]))
                ) / endo_speed
            else:
                g = np.zeros((3, 3), dtype=np.float64)
                if self.geometry.isScar_BZ[index] == 1:
                    ratio = self.scar_scale
                elif self.geometry.isScar_BZ[index] == 2:
                    ratio = self.border_zone_scale
                else:
                    ratio = 1.0
                np.fill_diagonal(
                    g,
                    [(fibre_speed * ratio) ** 2, (sheet_speed * ratio) ** 2, (normal_speed * ratio) ** 2],
                )
                q = self.geometry.edge_fibre_sheet_normal[index, :, :]
                aux2 = q @ g @ q.T
                aux3 = np.linalg.inv(aux2)
                ev = self.geometry.edge_vec[index, :]
                navigation_costs[index] = math.sqrt(float(ev @ aux3 @ ev))

        return navigation_costs, root_node_indexes, root_node_times

    def simulate_lat(self, param_dict):
        """Solve multi-source shortest-path activation times (ms) across all mesh nodes."""
        n_nodes = self.geometry.node_xyz.shape[0]
        predicted_lat = np.zeros(n_nodes, dtype=np.float64)
        visited_nodes = np.zeros(n_nodes, dtype=bool)
        temp_times = np.full(n_nodes, 1e6, dtype=np.float64)

        navigation_costs, eikonal_root_nodes, eikonal_root_lat = self._compute_edge_costs(param_dict)

        n_edges = self.geometry.edge.shape[0]
        nan_v = get_nan_value()
        adjacent_cost = []
        for i in range(n_nodes):
            not_nan = self.geometry.neighbours[i][self.geometry.neighbours[i] != nan_v]
            adjacent_cost.append(
                np.column_stack(
                    (
                        self.geometry.unfolded_edge[not_nan, 1],
                        navigation_costs[not_nan % n_edges],
                    )
                )
            )

        time_sorting = np.argsort(eikonal_root_lat)
        eikonal_root_nodes = eikonal_root_nodes[time_sorting]
        eikonal_root_lat = eikonal_root_lat[time_sorting]
        eikonal_root_lat = eikonal_root_lat - eikonal_root_lat[0]
        temp_times[eikonal_root_nodes] = eikonal_root_lat

        cumm_cost = float(eikonal_root_lat[0])
        initial_mask = eikonal_root_lat <= cumm_cost
        initial_roots = eikonal_root_nodes[initial_mask]
        initial_times = eikonal_root_lat[initial_mask]
        later_roots = eikonal_root_nodes[~initial_mask]
        later_times = eikonal_root_lat[~initial_mask]

        visited_nodes[initial_roots] = True
        predicted_lat[initial_roots] = initial_times

        next_nodes = np.vstack(
            [adjacent_cost[initial_roots[k]] + np.array([0.0, initial_times[k]]) for k in range(initial_roots.shape[0])]
        ).tolist()
        for k in range(later_roots.shape[0]):
            next_nodes.append([float(later_roots[k]), float(later_times[k])])

        next_nodes.sort(key=lambda x: x[1], reverse=True)
        active_node = int(eikonal_root_nodes[0])
        while visited_nodes[active_node] and len(next_nodes) > 0:
            next_edge = next_nodes.pop()
            active_node = int(next_edge[0])
            cumm_cost = float(next_edge[1])

        for _ in range(n_nodes - int(np.sum(visited_nodes))):
            visited_nodes[active_node] = True
            predicted_lat[active_node] = cumm_cost
            adjacents = (adjacent_cost[active_node] + np.array([0.0, cumm_cost])).tolist()
            for adj in adjacents:
                nb = int(adj[0])
                if not visited_nodes[nb] and temp_times[nb] > adj[1]:
                    insert_sorted(next_nodes, adj)
                    temp_times[nb] = adj[1]
            while visited_nodes[active_node] and len(next_nodes) > 0:
                next_edge = next_nodes.pop()
                active_node = int(next_edge[0])
                cumm_cost = float(next_edge[1])

        # Legacy integer +1 rounding
        return np.round(predicted_lat).astype(np.int32) + 1
