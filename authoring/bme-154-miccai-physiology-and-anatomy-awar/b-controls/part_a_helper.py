#!/usr/bin/env python3
"""Shared clean Part A repair helper for Controls 3 and 4 (fixes propagation, EP, ECG)."""

PROP_CODE = '''"""Repaired vectorized orthotropic tetrahedral Eikonal-Dijkstra propagation model."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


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
    def __init__(self, geometry, scar_scale=0.10, border_zone_scale=0.50, module_name="propagation_module", verbose=False):
        super().__init__(geometry=geometry, module_name=module_name, verbose=verbose)
        self.scar_scale = float(scar_scale)
        self.border_zone_scale = float(border_zone_scale)
        u = geometry.edge[:, 0]
        v = geometry.edge[:, 1]
        ev = geometry.node_xyz[u] - geometry.node_xyz[v]
        self._u = u
        self._v = v
        self._elen = np.linalg.norm(ev, axis=1)
        f = geometry.normalised_node_fibre_fibre
        s = geometry.normalised_node_fibre_sheet
        n = geometry.normalised_node_fibre_normal
        self._ef_u2 = np.sum(ev * f[u], axis=1) ** 2
        self._es_u2 = np.sum(ev * s[u], axis=1) ** 2
        self._en_u2 = np.sum(ev * n[u], axis=1) ** 2
        self._ef_v2 = np.sum(ev * f[v], axis=1) ** 2
        self._es_v2 = np.sum(ev * s[v], axis=1) ** 2
        self._en_v2 = np.sum(ev * n[v], axis=1) ** 2

    def simulate_lat(self, param_dict):
        vf = float(param_dict["fibre_speed"])
        vs = float(param_dict["sheet_speed"])
        vn = float(param_dict["normal_speed"])
        cu = np.sqrt(self._ef_u2 / (vf * vf) + self._es_u2 / (vs * vs) + self._en_u2 / (vn * vn))
        cv = np.sqrt(self._ef_v2 / (vf * vf) + self._es_v2 / (vs * vs) + self._en_v2 / (vn * vn))
        myo_cost = 0.5 * (cu + cv)
        base_cost = np.where(
            self.geometry.is_dense_endocardial,
            self._elen / float(param_dict["endo_dense_speed"]),
            np.where(self.geometry.is_sparse_endocardial, self._elen / float(param_dict["endo_sparse_speed"]), myo_cost),
        )
        mask = self.geometry.node_scar_mask
        s_scar = float(param_dict.get("scar_cv_scale", self.scar_scale))
        s_bz = float(param_dict.get("bz_cv_scale", self.border_zone_scale))
        m_node = np.where(mask == 1, s_scar, np.where(mask == 2, s_bz, 1.0))
        edge_cost = base_cost / (0.5 * (m_node[self._u] + m_node[self._v]))

        n_nodes = self.geometry.node_xyz.shape[0]
        roots = self.get_candidate_root_node_index()
        t_roots = self.get_candidate_root_node_time(purkinje_speed=float(param_dict["purkinje_speed"]))
        t_shift = t_roots - np.min(t_roots)

        rows = np.concatenate([self._u, self._v, np.full(roots.size, n_nodes, dtype=np.int32)])
        cols = np.concatenate([self._v, self._u, roots])
        vals = np.concatenate([edge_cost, edge_cost, t_shift + 1e-12])
        graph = csr_matrix((vals, (rows, cols)), shape=(n_nodes + 1, n_nodes + 1))
        dist = dijkstra(graph, directed=True, indices=n_nodes)[:n_nodes]
        return np.asarray(dist - np.min(dist), dtype=np.float64)
'''

EP_CODE = '''"""Repaired vectorized Reaction-Eikonal APD remodeling and bilinear Vm generator."""
import numpy as np


class Electrophysiology:
    def __init__(self, cellular_model, propagation_model, module_name="electrophysiology_module", verbose=False):
        self.cellular_model = cellular_model
        self.propagation_model = propagation_model
        self.module_name = module_name
        self.verbose = verbose


class ElectrophysiologyAPDmap(Electrophysiology):
    def __init__(self, cellular_model, propagation_model, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=480, module_name="electrophysiology_module", verbose=False):
        super().__init__(cellular_model=cellular_model, propagation_model=propagation_model, module_name=module_name, verbose=verbose)
        self.apd_bz_nz_ratio = float(apd_bz_nz_ratio)
        self.scar_vm_scale = float(scar_vm_scale)
        self.cycle_length = int(cycle_length)
        self._t_grid = np.arange(self.cycle_length, dtype=np.float64)[None, :]

    def generate_node_apd(self, param_dict):
        geom = self.propagation_model.geometry
        vc = self.propagation_model.get_node_vc()
        q = (
            float(param_dict["g_ab"]) * vc["ab_cut"]
            + float(param_dict["g_aprt"]) * vc["aprt"]
            + float(param_dict["g_rvlv"]) * vc["rvlv"]
            + float(param_dict["g_tm"]) * vc["tm"]
        )
        q_norm = (q - np.min(q)) / (np.max(q) - np.min(q) + 1e-8)
        apd0 = float(param_dict["apd_min"]) + q_norm * (float(param_dict["apd_max"]) - float(param_dict["apd_min"]))
        bz_ratio = float(param_dict.get("apd_bz_ratio", self.apd_bz_nz_ratio))
        mask = geom.node_scar_mask
        apd = np.where(mask == 2, apd0 * bz_ratio, apd0)
        table, apd_off = self.cellular_model.get_table()
        return np.clip(apd, float(apd_off), float(apd_off + table.shape[0] - 1))

    def generate_node_vm(self, param_dict, node_lat, node_celltype=None):
        apd = self.generate_node_apd(param_dict)
        table, apd_off = self.cellular_model.get_table()
        tau = self._t_grid - node_lat[:, None]
        active = tau >= 0.0
        af = np.clip(apd - float(apd_off), 0.0, float(table.shape[0] - 1) - 1e-9)
        a0 = np.floor(af).astype(np.int32)
        wa = (af - a0)[:, None]
        tau_c = np.clip(tau, 0.0, float(table.shape[1] - 1) - 1e-9)
        t0 = np.floor(tau_c).astype(np.int32)
        wt = tau_c - t0
        v00 = table[a0[:, None], t0]
        v01 = table[a0[:, None], t0 + 1]
        v10 = table[a0[:, None] + 1, t0]
        v11 = table[a0[:, None] + 1, t0 + 1]
        vm = (1.0 - wa) * ((1.0 - wt) * v00 + wt * v01) + wa * ((1.0 - wt) * v10 + wt * v11)
        vm = np.where(active, vm, 0.0)
        scar_vm = float(param_dict.get("scar_vm_scale", self.scar_vm_scale))
        mask = self.propagation_model.geometry.node_scar_mask
        vm = np.where(mask[:, None] == 1, vm * scar_vm, vm)
        return np.asarray(vm, dtype=np.float64), np.asarray(apd, dtype=np.float64)

    def simulate_electrophysiology(self, param_dict):
        lat = self.propagation_model.simulate_lat(param_dict)
        vm, apd = self.generate_node_vm(param_dict, node_lat=lat)
        return lat, apd, vm
'''

ECG_CODE = '''"""Repaired vectorized tetrahedral lead-field pseudo-ECG operator."""
import numpy as np


def zero_align_ecg(original_ecg):
    return original_ecg - 0.5 * (original_ecg[:, 0:1] + original_ecg[:, -1:])


class PseudoEcgTetFromVM:
    def __init__(self, electrode_positions, nodes_xyz, tetra, tetra_centre, mv_gain_scale=1.0, zero_align=True, verbose=False):
        self.electrode_positions = np.asarray(electrode_positions, dtype=np.float64)
        self.nodes_xyz = np.asarray(nodes_xyz, dtype=np.float64)
        self.tetra = np.asarray(tetra, dtype=np.int32)
        self.tetra_centre = np.asarray(tetra_centre, dtype=np.float64)
        self.mv_gain_scale = float(mv_gain_scale)
        self.zero_align = bool(zero_align)
        self.verbose = verbose
        self.nb_bsp = self.electrode_positions.shape[0]
        self.nb_leads = 8

        d = self.nodes_xyz[self.tetra[:, 3], :]
        a = self.nodes_xyz[self.tetra[:, 0], :] - d
        b = self.nodes_xyz[self.tetra[:, 1], :] - d
        c = self.nodes_xyz[self.tetra[:, 2], :] - d
        vol = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
        self._w_vol = vol / np.sum(vol)
        mg = np.stack((a, b, c), axis=-1)
        self._G = np.moveaxis(np.linalg.inv(mg), 1, 2)
        self._M8 = np.zeros((8, 10), dtype=np.float64)
        self._M8[0, 0], self._M8[0, 1] = 1.0, -1.0
        self._M8[1, 2], self._M8[1, 1] = 1.0, -1.0
        for i in range(6):
            self._M8[2 + i, 4 + i] = 1.0
            self._M8[2 + i, 0:3] = -1.0 / 3.0
        self._cache_dz = None
        self._cache_L = None

    def _get_lead_field(self, elec_dz_cm):
        dz = float(elec_dz_cm)
        if self._cache_dz == dz and self._cache_L is not None:
            return self._cache_L
        elec = self.electrode_positions.copy()
        if dz != 0.0:
            elec[4:10, 2] += dz
        r = self.tetra_centre[None, :, :] - elec[:, None, :]
        r_inv3 = np.sum(r ** 2, axis=2) ** (-1.5)
        dr = r * (r_inv3 * self._w_vol[None, :])[:, :, None]
        coeff = np.einsum("emj,mjk->emk", dr, self._G)
        L_bsp = np.zeros((10, self.nodes_xyz.shape[0]), dtype=np.float64)
        for k in range(3):
            np.add.at(L_bsp, (slice(None), self.tetra[:, k]), coeff[:, :, k])
        np.add.at(L_bsp, (slice(None), self.tetra[:, 3]), -np.sum(coeff, axis=2))
        L_ecg = self._M8 @ L_bsp
        self._cache_dz = dz
        self._cache_L = L_ecg
        return L_ecg

    def calculate_ecg(self, lat, vm, elec_dz_cm=0.0, global_gain=1.0):
        L_ecg = self._get_lead_field(elec_dz_cm)
        ecg = L_ecg @ vm
        if self.zero_align:
            ecg = zero_align_ecg(ecg)
        return np.asarray(ecg * (self.mv_gain_scale * float(global_gain)), dtype=np.float64)
'''


def install_part_a_fix():
    with open("/workspace/cardiac_dt/simulation/propagation_models.py", "w", encoding="utf-8") as f:
        f.write(PROP_CODE)
    with open("/workspace/cardiac_dt/simulation/electrophysiology_functions.py", "w", encoding="utf-8") as f:
        f.write(EP_CODE)
    with open("/workspace/cardiac_dt/simulation/ecg_functions.py", "w", encoding="utf-8") as f:
        f.write(ECG_CODE)
