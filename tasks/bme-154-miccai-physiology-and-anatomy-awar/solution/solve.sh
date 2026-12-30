#!/usr/bin/env bash
set -euo pipefail

# Reference solution for Cardiac Digital Twin Forward Calibration & Inverse MI Inference.
# Part A: Repair and accelerate cardiac_dt/simulation/{propagation_models,electrophysiology_functions,ecg_functions}.py
# Part B: Implement GPU-accelerated differentiable physiology- & anatomy-aware inverse MI inference engine.

cat <<'EOF' > /workspace/cardiac_dt/simulation/propagation_models.py
"""Orthotropic tetrahedral Eikonal-Dijkstra cardiac electrical propagation model with scar/BZ remodeling."""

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
    """
    Vectorized exact orthotropic Eikonal-Dijkstra propagation model on a tetrahedral mesh:
    - Symmetric endpoint-averaged orthotropic myocardial edge cost (fibre/sheet/normal)
    - Isotropic fast dense/sparse endocardial layer propagation
    - Endpoint-averaged scar/BZ conduction velocity scaling (prevents transition-edge leakage)
    - Exact float64 multi-source shortest-path local activation times shifted to min(LAT) = 0.0 ms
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

        edges = self.geometry.edge
        u = edges[:, 0]
        v = edges[:, 1]
        ev = self.geometry.edge_vec
        self._u = u
        self._v = v
        self._elen = np.linalg.norm(ev, axis=1)

        self._pf_u = np.sum(ev * self.geometry.normalised_node_fibre_fibre[u], axis=1)
        self._ps_u = np.sum(ev * self.geometry.normalised_node_fibre_sheet[u], axis=1)
        self._pn_u = np.sum(ev * self.geometry.normalised_node_fibre_normal[u], axis=1)

        self._pf_v = np.sum(ev * self.geometry.normalised_node_fibre_fibre[v], axis=1)
        self._ps_v = np.sum(ev * self.geometry.normalised_node_fibre_sheet[v], axis=1)
        self._pn_v = np.sum(ev * self.geometry.normalised_node_fibre_normal[v], axis=1)

        n_nodes = self.geometry.node_xyz.shape[0]
        root_nodes = self.get_candidate_root_node_index()
        self._rows = np.concatenate([u, v, np.full(root_nodes.shape[0], n_nodes, dtype=np.int32)])
        self._cols = np.concatenate([v, u, root_nodes])

    def _compute_edge_costs(self, param_dict):
        vf = float(param_dict["fibre_speed"])
        vs = float(param_dict["sheet_speed"])
        vn = float(param_dict["normal_speed"])
        vd = float(param_dict["endo_dense_speed"])
        vsp = float(param_dict["endo_sparse_speed"])
        vpk = float(param_dict["purkinje_speed"])

        c_u = np.sqrt((self._pf_u / vf) ** 2 + (self._ps_u / vs) ** 2 + (self._pn_u / vn) ** 2)
        c_v = np.sqrt((self._pf_v / vf) ** 2 + (self._ps_v / vs) ** 2 + (self._pn_v / vn) ** 2)
        myo_cost = 0.5 * (c_u + c_v)

        base_cost = np.where(
            self.geometry.is_dense_endocardial,
            self._elen / vd,
            np.where(self.geometry.is_sparse_endocardial, self._elen / vsp, myo_cost),
        )

        mask = self.geometry.node_scar_mask
        node_mult = np.ones(mask.shape[0], dtype=np.float64)
        node_mult[mask == 1] = self.scar_scale
        node_mult[mask == 2] = self.border_zone_scale
        edge_mult = 0.5 * (node_mult[self._u] + node_mult[self._v])

        navigation_costs = base_cost / edge_mult
        root_node_indexes = self.get_candidate_root_node_index()
        root_node_times = self.get_candidate_root_node_time(purkinje_speed=vpk)
        return navigation_costs, root_node_indexes, root_node_times

    def simulate_lat(self, param_dict):
        """Solve exact float64 multi-source Dijkstra shortest-path LATs (ms) shifted so min(LAT) = 0."""
        n_nodes = self.geometry.node_xyz.shape[0]
        navigation_costs, _, root_times = self._compute_edge_costs(param_dict)

        rt = (root_times - np.min(root_times)) + 1.0
        data = np.concatenate([navigation_costs, navigation_costs, rt])
        graph = csr_matrix((data, (self._rows, self._cols)), shape=(n_nodes + 1, n_nodes + 1))
        lat = dijkstra(graph, directed=True, indices=n_nodes)[:n_nodes]
        return (lat - np.min(lat)).astype(np.float64)
EOF

cat <<'EOF' > /workspace/cardiac_dt/simulation/electrophysiology_functions.py
"""Whole-organ cardiac electrophysiology model with spatial APD heterogeneity and infarct remodeling."""

import numba
import numpy as np


@numba.njit(cache=True)
def _bilinear_vm_kernel(table, apd_off, node_apd, node_lat, mask, scar_vm_scale, t_len):
    n_nodes = node_apd.shape[0]
    n_apd = table.shape[0]
    n_t = table.shape[1]
    vm = np.zeros((n_nodes, t_len), dtype=np.float64)
    max_a = float(n_apd - 1) - 1e-9
    max_t = float(n_t - 1) - 1e-9
    for i in range(n_nodes):
        af = node_apd[i] - float(apd_off)
        if af < 0.0:
            af = 0.0
        elif af > max_a:
            af = max_a
        a0 = int(af)
        a1 = a0 + 1 if a0 + 1 < n_apd else n_apd - 1
        fa = af - float(a0)
        om_fa = 1.0 - fa

        lat_i = node_lat[i]
        scale = scar_vm_scale if mask[i] == 1 else 1.0
        for ti in range(t_len):
            tau = float(ti) - lat_i
            if tau < 0.0:
                continue
            if tau > max_t:
                tau = max_t
            t0 = int(tau)
            t1 = t0 + 1 if t0 + 1 < n_t else n_t - 1
            ft = tau - float(t0)
            om_ft = 1.0 - ft
            v0 = om_ft * table[a0, t0] + ft * table[a0, t1]
            v1 = om_ft * table[a1, t0] + ft * table[a1, t1]
            vm[i, ti] = (om_fa * v0 + fa * v1) * scale
    return vm


class Electrophysiology:
    def __init__(self, cellular_model, propagation_model, module_name="electrophysiology_module", verbose=False):
        self.cellular_model = cellular_model
        self.propagation_model = propagation_model
        self.module_name = module_name
        self.verbose = verbose


class ElectrophysiologyAPDmap(Electrophysiology):
    """
    Repaired Reaction-Eikonal transmembrane voltage generator:
    - Applies BZ APD remodeling ratio to actual nodal APD (clipped to dictionary range [100, 450] ms)
    - Uses exact continuous bilinear interpolation in (APD, t - LAT) over the Mitchell-Schaeffer table
    - Applies dense scar core excitability attenuation (scar_vm_scale)
    """

    def __init__(
        self,
        cellular_model,
        propagation_model,
        apd_bz_nz_ratio=1.30,
        scar_vm_scale=0.15,
        cycle_length=480,
        module_name="electrophysiology_module",
        verbose=False,
    ):
        super().__init__(
            cellular_model=cellular_model,
            propagation_model=propagation_model,
            module_name=module_name,
            verbose=verbose,
        )
        self.apd_bz_nz_ratio = float(apd_bz_nz_ratio)
        self.scar_vm_scale = float(scar_vm_scale)
        self.cycle_length = int(cycle_length)

    def generate_node_apd(self, param_dict):
        """Compute node-wise APD90 (ms) with spatial gradients and actual-APD BZ remodeling."""
        geometry = self.propagation_model.geometry
        apd_max = float(param_dict["apd_max"])
        apd_min = float(param_dict["apd_min"])
        node_vc = self.propagation_model.get_node_vc()

        gradient_map = (
            float(param_dict["g_ab"]) * node_vc["ab_cut"]
            + float(param_dict["g_aprt"]) * node_vc["aprt"]
            + float(param_dict["g_rvlv"]) * node_vc["rvlv"]
            + float(param_dict["g_tm"]) * node_vc["tm"]
        )
        q_norm = (gradient_map - np.amin(gradient_map)) / (
            np.amax(gradient_map) - np.amin(gradient_map) + 1e-8
        )
        apd0 = apd_min + q_norm * (apd_max - apd_min)

        bz_ratio = float(param_dict.get("apd_bz_ratio", self.apd_bz_nz_ratio))
        apd = apd0.copy()
        mask = geometry.node_scar_mask
        apd[mask == 2] = apd0[mask == 2] * bz_ratio

        apd_lo = float(getattr(self.cellular_model, "apd_min", 100))
        apd_hi = float(getattr(self.cellular_model, "apd_max", 450))
        return np.clip(apd, apd_lo, apd_hi)

    def generate_node_vm(self, param_dict, node_lat, node_celltype=None):
        """Synthesize node-wise transmembrane potential Vm(N, T) via fast exact bilinear interpolation."""
        node_apd = self.generate_node_apd(param_dict)
        table, apd_off = self.cellular_model.get_table()
        scar_vm_scale = float(param_dict.get("scar_vm_scale", self.scar_vm_scale))
        mask = self.propagation_model.geometry.node_scar_mask
        vm = _bilinear_vm_kernel(
            table,
            int(apd_off),
            np.asarray(node_apd, dtype=np.float64),
            np.asarray(node_lat, dtype=np.float64),
            np.asarray(mask, dtype=np.int32),
            scar_vm_scale,
            int(self.cycle_length),
        )
        return vm, node_apd

    def simulate_electrophysiology(self, param_dict):
        node_celltype = self.propagation_model.get_node_celltype()
        lat = self.propagation_model.simulate_lat(param_dict)
        vm, apd = self.generate_node_vm(param_dict, node_lat=lat, node_celltype=node_celltype)
        return lat, apd, vm
EOF

cat <<'EOF' > /workspace/cardiac_dt/simulation/ecg_functions.py
"""Volumetric tetrahedral pseudo-ECG forward operator using exact factored lead-field matrix."""

import numpy as np


def zero_align_ecg(original_ecg):
    """Subtract the midpoint of the start (t=0) and end (t=T-1) isoelectric samples per lead."""
    return original_ecg - 0.5 * (original_ecg[:, 0:1] + original_ecg[:, -1:])


class PseudoEcgTetFromVM:
    """
    Repaired and accelerated tetrahedral volumetric dipole pseudo-ECG operator.
    Factors the tetrahedral gradient and inverse-distance solid-angle dipole integral into an
    exact linear lead-field matrix L8 (8, N), supporting precordial vertical shift (elec_dz_cm),
    isoelectric baseline alignment, and calibrated physical mV scaling.
    """

    def __init__(
        self,
        electrode_positions,
        nodes_xyz,
        tetra,
        tetra_centre,
        mv_gain_scale=1.0,
        zero_align=True,
        verbose=False,
    ):
        self.electrode_positions = np.asarray(electrode_positions, dtype=np.float64)
        self.nodes_xyz = np.asarray(nodes_xyz, dtype=np.float64)
        self.tetra = np.asarray(tetra, dtype=np.int32)
        self.tetra_centre = np.asarray(tetra_centre, dtype=np.float64)
        self.mv_gain_scale = float(mv_gain_scale)
        self.zero_align = bool(zero_align)
        self.verbose = verbose
        self.nb_bsp = self.electrode_positions.shape[0]
        self.nb_leads = 8
        self._precompute_tetra_geometry()
        self.lead_field_nominal = self.compute_lead_field(self.electrode_positions)

    def _precompute_tetra_geometry(self):
        d = self.nodes_xyz[self.tetra[:, 3], :]
        a = self.nodes_xyz[self.tetra[:, 0], :] - d
        b = self.nodes_xyz[self.tetra[:, 1], :] - d
        c = self.nodes_xyz[self.tetra[:, 2], :] - d
        t_vol = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
        self._t_volumes = t_vol / np.sum(t_vol)
        mg = np.stack((a, b, c), axis=-1)
        self.dxyz = np.linalg.inv(mg).transpose(0, 2, 1)

    def compute_lead_field(self, electrode_positions):
        """Assemble exact (8, N) lead-field matrix for the given 10 torso electrode positions."""
        n_nodes = self.nodes_xyz.shape[0]
        r = self.tetra_centre[None, :, :] - electrode_positions[:, None, :]
        r_inv3 = np.sum(r ** 2, axis=2) ** (-1.5)
        dr = r * (r_inv3 * self._t_volumes[None, :])[:, :, None]

        w012 = np.einsum("emd,mdk->emk", dr, self.dxyz)
        w3 = -np.sum(w012, axis=2, keepdims=True)
        w = np.concatenate([w012, w3], axis=2)

        l_bsp = np.zeros((electrode_positions.shape[0], n_nodes), dtype=np.float64)
        for k in range(4):
            np.add.at(l_bsp, (slice(None), self.tetra[:, k]), w[:, :, k])

        l8 = np.zeros((8, n_nodes), dtype=np.float64)
        l8[0, :] = l_bsp[0, :] - l_bsp[1, :]
        l8[1, :] = l_bsp[2, :] - l_bsp[1, :]
        wct = (l_bsp[0, :] + l_bsp[1, :] + l_bsp[2, :]) / 3.0
        l8[2:8, :] = l_bsp[4:10, :] - wct[None, :]
        return l8

    def calculate_ecg(self, lat, vm, elec_dz_cm=0.0, global_gain=1.0):
        """Compute calibrated 8-lead QRS-T ECG (8, T) in mV."""
        dz = float(elec_dz_cm)
        if abs(dz) > 1e-12:
            elec = self.electrode_positions.copy()
            elec[4:10, 2] += dz
            l8 = self.compute_lead_field(elec)
        else:
            l8 = self.lead_field_nominal

        ecg = l8 @ vm
        if self.zero_align:
            ecg = zero_align_ecg(ecg)
        return ecg * self.mv_gain_scale * float(global_gain)
EOF

cat <<'EOF' > /workspace/cardiac_dt/inference/inverse_engine.py
"""
GPU-accelerated Differentiable Physiology- and Anatomy-Aware Cardiac Digital Twin Inverse MI Engine.
Couples:
  1. Physiological ST-T/QRS high-frequency roughness & flat-saturation gating (isolates burst/clipped
     artifact leads without suppressing smooth physiological STEMI/NSTEMI ST-T shifts)
  2. Exact implicit-differentiation pure-GPU batched orthotropic Eikonal solver
  3. Fused bilinear Mitchell-Schaeffer repolarization & BZ APD remodeling (F.grid_sample)
  4. Exact degree-4 polynomial tetrahedral volumetric lead-field L8(elec_dz_cm) over [-2, +2] cm
  5. Multi-dz, multi-dt, multi-phenotype global 17-AHA single-lobe & 2-foci bifocal seeding
  6. Joint free-dz differentiable field refinement (transmural + subendo + bifocal) + exact-LAT
     full-resolution coupled EP polish & MDL model selection
"""

from collections import deque
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from cardiac_dt.infarct.scar_synthesis import build_border_zone_halo
from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.simulator_functions import forward_simulate
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS

_DZ_REG = 1.5e-4
_GAIN_REG = 0.020


class _BatchedEikonalGPU(torch.autograd.Function):
    """
    Fused pure-GPU batched Bellman-Ford Eikonal forward with zero-atomicAdd bit-deterministic
    implicit DAG adjoint directly w.r.t. (node_mult, cv_scale) — avoids 50-neighbor index_backward!
    """

    @staticmethod
    def forward(ctx, node_mult, cv_scale, nbr_cost, base_root_t, nbr_idx, valid_nbr, root_nodes, n_iters):
        bsz, n_nodes = node_mult.shape
        edge_mult = 0.5 * (node_mult.unsqueeze(-1) + node_mult[:, nbr_idx])
        w = (nbr_cost.unsqueeze(0) / cv_scale.view(bsz, 1, 1)) / edge_mult
        rt = base_root_t.unsqueeze(0) / cv_scale.view(bsz, 1)
        rt_shift = rt - rt.min(dim=1, keepdim=True).values

        lat = torch.full((bsz, n_nodes), 1e4, dtype=node_mult.dtype, device=node_mult.device)
        lat[:, root_nodes] = rt_shift
        for _ in range(n_iters):
            cand = lat[:, nbr_idx] + w
            best_v = cand.min(dim=-1).values
            lat = torch.minimum(lat, best_v)

        cand = lat[:, nbr_idx] + w
        best_v, best_k = cand.min(dim=-1)
        is_root = torch.zeros((bsz, n_nodes), dtype=torch.bool, device=node_mult.device)
        is_root[:, root_nodes] = True
        use_nbr = (~is_root) | (best_v < lat - 1e-5)
        node_ar = torch.arange(n_nodes, device=node_mult.device).unsqueeze(0)
        parent_node = nbr_idx[node_ar, best_k]
        c_act = nbr_cost[node_ar, best_k]
        ctx.save_for_backward(
            node_mult, cv_scale, c_act, rt_shift, parent_node, use_nbr, root_nodes, nbr_idx, valid_nbr
        )
        ctx.n_iters = n_iters
        return lat

    @staticmethod
    def backward(ctx, grad_lat):
        (
            node_mult, cv_scale, c_act, rt_shift, parent_node, use_nbr, root_nodes, nbr_idx, valid_nbr
        ) = ctx.saved_tensors
        bsz, n_nodes = grad_lat.shape
        cur = grad_lat
        acc = grad_lat.clone()
        mask_f = use_nbr.to(grad_lat.dtype)
        # 100% bit-deterministic neighbor-gather DAG adjoint (zero CUDA atomicAdd nondeterminism)
        node_ids = torch.arange(n_nodes, device=grad_lat.device).view(1, n_nodes, 1)
        is_child_f = ((parent_node[:, nbr_idx] == node_ids) & valid_nbr.unsqueeze(0)).to(grad_lat.dtype)
        for _ in range(ctx.n_iters):
            flow = cur * mask_f
            nxt = (flow[:, nbr_idx] * is_child_f).sum(dim=-1)
            acc = acc + nxt
            cur = nxt

        g_w = acc * mask_f
        m_act = 0.5 * (node_mult + node_mult.gather(1, parent_node))
        w_act = (c_act / cv_scale.view(bsz, 1)) / m_act
        q_edge = -0.5 * g_w * (w_act / m_act)
        grad_node_mult = q_edge + (q_edge[:, nbr_idx] * is_child_f).sum(dim=-1)

        g_rt = acc[:, root_nodes] * (~use_nbr[:, root_nodes]).to(grad_lat.dtype)
        grad_cv = (-(g_w * w_act).sum(dim=1) - (g_rt * rt_shift).sum(dim=1)) / cv_scale
        return grad_node_mult, grad_cv, None, None, None, None, None, None


class _DifferentiableCardiacDT:
    """Precomputed pure-GPU differentiable forward twin built directly from cardiac_dt.simulation."""

    def __init__(self, mesh_dict, meta_dict, device):
        self.device = device
        self.n_samples = int(meta_dict.get("n_samples", 480))
        self.bz_radius = float(meta_dict.get("bz_radius_cm", 0.85))
        self.scar_cv = float(meta_dict.get("scar_cv_scale", NOMINAL_EP_PARAMS["scar_cv_scale"]))
        self.bz_cv = float(meta_dict.get("bz_cv_scale", NOMINAL_EP_PARAMS["bz_cv_scale"]))
        self.scar_vm = float(meta_dict.get("scar_vm_scale", NOMINAL_EP_PARAMS["scar_vm_scale"]))
        self.mv_scale = float(meta_dict.get("mv_gain_scale", 1.0))

        self.geom = EikonalGeometry_withScar(mesh_dict)
        self.prop = EikonalDjikstraTet_withScar(
            geometry=self.geom, scar_scale=self.scar_cv, border_zone_scale=self.bz_cv
        )
        self.ecg_op = PseudoEcgTetFromVM(
            electrode_positions=self.geom.get_electrode_xyz(),
            nodes_xyz=self.geom.get_node_xyz(),
            tetra=self.geom.get_tetra(),
            tetra_centre=self.geom.get_tetra_centre(),
            mv_gain_scale=self.mv_scale,
            zero_align=True,
        )
        ms_dict = get_shared_ms_dictionary(apd_min=100, apd_max=450, cycle_length=self.n_samples)
        ms_table, apd_off = ms_dict.get_table()

        self.n_nodes = self.geom.node_xyz.shape[0]
        self.ms_table = torch.tensor(ms_table, dtype=torch.float32, device=device)
        self.ms_table_4d = self.ms_table.view(1, 1, ms_table.shape[0], ms_table.shape[1])
        self.ms_h_m1 = float(ms_table.shape[0] - 1)
        self.ms_w_m1 = float(ms_table.shape[1] - 1)
        self.apd_offset = float(apd_off)
        self.t_grid_full = torch.arange(self.n_samples, dtype=torch.float32, device=device)
        self.t_grid_half = self.t_grid_full[::2]
        self.t_grid_third = self.t_grid_full[::3]

        # Exact degree-4 polynomial lead-field representation L8(dz) over [-2.0, +2.0] cm (<4e-5 rel err)
        dz_poly_pts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
        l8_poly_samples = []
        for dz_v in dz_poly_pts:
            if abs(dz_v) < 1e-12:
                l8_poly_samples.append(self.ecg_op.lead_field_nominal)
            else:
                el = self.geom.electrode_xyz.copy()
                el[4:10, 2] += dz_v
                l8_poly_samples.append(self.ecg_op.compute_lead_field(el))
        l8_stack = np.stack(l8_poly_samples, axis=0)
        vand = np.vander(dz_poly_pts, N=5, increasing=True)
        poly_coeffs = np.linalg.solve(vand, l8_stack.reshape(5, -1)).reshape(5, 8, self.n_nodes)
        self.l8_poly = torch.tensor(poly_coeffs, dtype=torch.float32, device=device)

        # Precompute exact screening grid L8(dz) for dz in (-1.6, -0.8, 0.0, +0.8, +1.6) cm
        self.dz_grid_vals = np.array([-1.6, -0.8, 0.0, 0.8, 1.6], dtype=np.float32)
        dz_g_t = torch.tensor(self.dz_grid_vals, dtype=torch.float32, device=device)
        self.l8_grid = self.eval_l8_poly(dz_g_t)

        self.geom.set_scar_mask(np.zeros(self.n_nodes, dtype=np.int32))
        base_costs, root_nodes, base_root_t = self.prop._compute_edge_costs(NOMINAL_EP_PARAMS)
        self.lat_healthy_nom = torch.tensor(
            self.prop.simulate_lat(NOMINAL_EP_PARAMS), dtype=torch.float32, device=device
        )

        edges = self.geom.edge
        adj = [[] for _ in range(self.n_nodes)]
        adj_c = [[] for _ in range(self.n_nodes)]
        for i in range(edges.shape[0]):
            u, v = int(edges[i, 0]), int(edges[i, 1])
            c = float(base_costs[i])
            adj[u].append(v)
            adj_c[u].append(c)
            adj[v].append(u)
            adj_c[v].append(c)

        # Adaptive Bellman-Ford hop bound via BFS depth from Purkinje roots + generous detour margin
        dist_bfs = [-1] * self.n_nodes
        q_bfs = deque()
        for rn in root_nodes:
            rni = int(rn)
            dist_bfs[rni] = 0
            q_bfs.append(rni)
        max_hop = 0
        while q_bfs:
            u = q_bfs.popleft()
            du = dist_bfs[u] + 1
            for v in adj[u]:
                if dist_bfs[v] < 0:
                    dist_bfs[v] = du
                    if du > max_hop:
                        max_hop = du
                    q_bfs.append(v)
        self.eikonal_iters = int(min(34, max(22, max_hop + 10)))

        max_d = max(len(a) for a in adj)
        nbr_idx = np.zeros((self.n_nodes, max_d), dtype=np.int64)
        nbr_cost = np.full((self.n_nodes, max_d), 1e6, dtype=np.float32)
        valid_nbr = np.zeros((self.n_nodes, max_d), dtype=bool)
        for i in range(self.n_nodes):
            d = len(adj[i])
            nbr_idx[i, :d] = adj[i]
            nbr_cost[i, :d] = adj_c[i]
            valid_nbr[i, :d] = True

        self.nbr_idx = torch.tensor(nbr_idx, dtype=torch.long, device=device)
        self.nbr_cost = torch.tensor(nbr_cost, dtype=torch.float32, device=device)
        self.valid_nbr = torch.tensor(valid_nbr, dtype=torch.bool, device=device)
        self.root_nodes = torch.tensor(root_nodes, dtype=torch.long, device=device)
        self.base_root_t = torch.tensor(base_root_t, dtype=torch.float32, device=device)

        vc = self.geom.node_vc
        self.ab = torch.tensor(vc["ab_cut"], dtype=torch.float32, device=device)
        self.aprt = torch.tensor(vc["aprt"], dtype=torch.float32, device=device)
        self.rvlv = torch.tensor(vc["rvlv"], dtype=torch.float32, device=device)
        self.tm = torch.tensor(vc["tm"], dtype=torch.float32, device=device)
        self.rt = torch.tensor(vc["rt"], dtype=torch.float32, device=device)
        self.lv_mask = torch.tensor((vc["tv"] < 0.5).astype(np.float32), device=device)
        self.pts = torch.tensor(self.geom.node_xyz, dtype=torch.float32, device=device)

        tree = cKDTree(self.geom.node_xyz)
        pairs = tree.query_pairs(r=self.bz_radius, output_type="ndarray")
        bz_n = [[] for _ in range(self.n_nodes)]
        for a, b in pairs:
            bz_n[a].append(b)
            bz_n[b].append(a)
        max_bz = max((len(x) for x in bz_n), default=1)
        bz_arr = np.arange(self.n_nodes)[:, None].repeat(max_bz, axis=1)
        for i, nb in enumerate(bz_n):
            if nb:
                bz_arr[i, : len(nb)] = nb
        self.bz_nbrs = torch.tensor(bz_arr, dtype=torch.long, device=device)

    def eval_l8_poly(self, elec_dz):
        """Evaluate exact degree-4 polynomial lead-field matrix L8(dz) of shape (B, 8, N)."""
        d1 = elec_dz
        d2 = d1 * d1
        d3 = d2 * d1
        d4 = d2 * d2
        p = torch.stack((torch.ones_like(d1), d1, d2, d3, d4), dim=1)
        return torch.einsum("bp,pln->bln", p, self.l8_poly)

    def compute_lat_and_bz(self, p_scar, cv_scale):
        p_s = p_scar * self.lv_mask.unsqueeze(0)
        dil = p_s[:, self.bz_nbrs].max(dim=-1).values
        p_bz = ((1.0 - p_s) * dil * self.lv_mask.unsqueeze(0)).clamp(0.0, 1.0)

        node_mult = (1.0 - (1.0 - self.scar_cv) * p_s - (1.0 - self.bz_cv) * p_bz).clamp(min=0.05)
        lat = _BatchedEikonalGPU.apply(
            node_mult, cv_scale, self.nbr_cost, self.base_root_t,
            self.nbr_idx, self.valid_nbr, self.root_nodes, self.eikonal_iters
        )
        lat = lat - lat.min(dim=1, keepdim=True).values
        return lat, p_s, p_bz

    def _get_t_grid(self, stride):
        if stride == 1:
            return self.t_grid_full
        if stride == 2:
            return self.t_grid_half
        return self.t_grid_third

    def compute_vm_from_lat(self, lat, p_s, p_bz, apd_max, apd_min, g_tm, apd_bz_ratio, stride=1):
        bsz = lat.shape[0]
        t_grid = self._get_t_grid(stride)

        q = (
            float(NOMINAL_EP_PARAMS["g_ab"]) * self.ab.unsqueeze(0)
            + float(NOMINAL_EP_PARAMS["g_aprt"]) * self.aprt.unsqueeze(0)
            + float(NOMINAL_EP_PARAMS["g_rvlv"]) * self.rvlv.unsqueeze(0)
            + g_tm.view(bsz, 1) * self.tm.unsqueeze(0)
        )
        q_min = q.min(dim=1, keepdim=True).values
        q_max = q.max(dim=1, keepdim=True).values
        qn = (q - q_min) / (q_max - q_min + 1e-8)
        apd0 = apd_min.view(bsz, 1) + qn * (apd_max - apd_min).view(bsz, 1)
        apd = apd0 * (1.0 + p_bz * (apd_bz_ratio.view(bsz, 1) - 1.0))
        apd_c = apd.clamp(self.apd_offset, self.apd_offset + self.ms_h_m1)

        tau = t_grid.view(1, 1, -1) - lat.unsqueeze(-1)
        valid = torch.sigmoid((tau + 0.5) * 4.0)
        tau_c = tau.clamp(0.0, self.ms_w_m1)
        gx = 2.0 * (tau_c / self.ms_w_m1) - 1.0
        gy = (2.0 * ((apd_c - self.apd_offset) / self.ms_h_m1) - 1.0).unsqueeze(-1).expand_as(gx)
        grid = torch.stack((gx, gy), dim=-1)
        vm = F.grid_sample(
            self.ms_table_4d.expand(bsz, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1) * valid
        vm = vm * (1.0 - (1.0 - self.scar_vm) * p_s.unsqueeze(-1))
        return vm

    def shift_ecg_batch(self, ecg, dt_shift, stride=1):
        """Differentiable zero-padded linear interpolation shift matching np.interp(t - dt, t, ecg)."""
        bsz, n_l, t_len = ecg.shape
        t_grid = self._get_t_grid(stride)
        s_ms = t_grid.view(1, 1, t_len) - dt_shift.view(bsz, 1, 1)
        s_idx = s_ms / float(stride)
        in_b = ((s_idx >= 0.0) & (s_idx <= float(t_len - 1))).to(ecg.dtype)
        sc = s_idx.clamp(0.0, float(t_len - 1) - 1e-4)
        i0 = sc.floor().long().expand(bsz, n_l, t_len)
        f_sh = (sc - sc.floor()).expand(bsz, n_l, t_len)
        return (
            (1.0 - f_sh) * torch.gather(ecg, 2, i0)
            + f_sh * torch.gather(ecg, 2, i0 + 1)
        ) * in_b

    def project_ecg_from_vm(self, vm, elec_dz, global_gain, dt_shift, stride=1):
        bsz = vm.shape[0]
        l8 = self.eval_l8_poly(elec_dz)
        ecg = torch.einsum("bln,bnt->blt", l8, vm)
        ecg = ecg - 0.5 * (ecg[:, :, 0:1] + ecg[:, :, -1:])
        ecg = ecg * self.mv_scale * global_gain.view(bsz, 1, 1)
        return self.shift_ecg_batch(ecg, dt_shift, stride=stride)

    def forward_from_fixed_lat(
        self, lat_base, p_s, p_bz, cv_scale, apd_max, apd_min, g_tm, apd_bz_ratio, dt_shift, elec_dz, global_gain, stride=1
    ):
        """Exact zero-Eikonal forward pass when the discrete scar topology is fixed."""
        bsz = cv_scale.shape[0]
        lat = lat_base / cv_scale.view(bsz, 1)
        vm = self.compute_vm_from_lat(lat, p_s, p_bz, apd_max, apd_min, g_tm, apd_bz_ratio, stride=stride)
        return self.project_ecg_from_vm(vm, elec_dz, global_gain, dt_shift, stride=stride)

    def forward_batch(
        self, p_scar, cv_scale, apd_max, apd_min, g_tm, apd_bz_ratio, dt_shift, elec_dz, global_gain, stride=1
    ):
        lat, p_s, p_bz = self.compute_lat_and_bz(p_scar, cv_scale)
        vm = self.compute_vm_from_lat(lat, p_s, p_bz, apd_max, apd_min, g_tm, apd_bz_ratio, stride=stride)
        ecg_sh = self.project_ecg_from_vm(vm, elec_dz, global_gain, dt_shift, stride=stride)
        return ecg_sh, lat, p_bz


def _linear_detrend_torch(ecg, stride=1):
    """Differentiable linear baseline detrending anchored at start [0:4ms] and late TP [-20ms:]."""
    t_len = ecg.shape[-1]
    n0 = max(1, 4 // stride)
    n1 = max(2, 20 // stride)
    u = torch.linspace(0.0, 1.0, t_len, dtype=ecg.dtype, device=ecg.device).view(1, 1, t_len)
    y0 = ecg[..., :n0].mean(dim=-1, keepdim=True)
    y1 = ecg[..., -n1:].mean(dim=-1, keepdim=True)
    return ecg - (y0 * (1.0 - u) + y1 * u)


def _estimate_physiological_lead_quality(ecg_obs):
    """
    Detect non-physiological burst/saturated leads via ST-T/full-trace 2nd-difference roughness,
    12-45 Hz FFT power, and flat rail-clipping saturation detection.
    Smooth physiological STEMI/NSTEMI ST-T shifts keep full weight 1.0.
    """
    stt = ecg_obs[:, 150:420]
    d2_stt = np.diff(stt, n=2, axis=1)
    rough_stt = np.sqrt(np.mean(d2_stt ** 2, axis=1)) + 1e-8
    ratio_r = rough_stt / float(np.median(rough_stt))

    fft_pow = np.abs(np.fft.rfft(stt, axis=1)) ** 2
    freqs = np.fft.rfftfreq(stt.shape[1], d=0.001)
    hf_mask = (freqs >= 12.0) & (freqs <= 45.0)
    hf_e = np.sqrt(np.mean(fft_pow[:, hf_mask], axis=1)) + 1e-8
    ratio_hf = hf_e / float(np.median(hf_e))

    full_seg = ecg_obs[:, 15:465]
    d2_full = np.diff(full_seg, n=2, axis=1)
    rough_full = np.sqrt(np.mean(d2_full ** 2, axis=1)) + 1e-8
    ratio_full = rough_full / float(np.median(rough_full))

    # Detect sustained flat rail-saturation at +-1.5 mV clip boundary
    flat_clip = np.sum(
        (np.abs(np.diff(ecg_obs, axis=1)) < 1e-4) & (np.abs(ecg_obs[:, 1:]) >= 1.45), axis=1
    )
    stt_rail = np.sum(np.abs(ecg_obs[:, 150:435]) >= 1.47, axis=1)
    sat_flag = (flat_clip >= 5) | (stt_rail >= 8)

    score = np.maximum(np.maximum(ratio_r, ratio_hf), 0.75 * ratio_full)
    score = np.where(sat_flag, np.maximum(score, 10.0), score)
    w = np.where(score <= 2.2, 1.0, 1.0 / ((score / 2.2) ** 4))
    w = w / (np.mean(w) + 1e-8)
    return w


def _adaptive_lead_weights(pred, t_ref_det, base_q_w, threshold_mult=3.2, stride=1):
    """Combine physiological signal-quality weights with gentle post-fit residual outlier rejection."""
    pred_det = _linear_detrend_torch(pred, stride=stride)
    res_l = torch.sqrt(torch.mean((pred_det - t_ref_det) ** 2, dim=2) + 1e-8)
    clean_mask = base_q_w > 0.5
    if clean_mask.sum() >= 4:
        med = torch.median(res_l[:, clean_mask], dim=1, keepdim=True).values + 5e-4
    else:
        med = torch.median(res_l, dim=1, keepdim=True).values + 5e-4
    ratio = res_l / (threshold_mult * med)
    w_res = torch.where(ratio <= 1.0, torch.ones_like(ratio), 1.0 / (ratio ** 3.0))
    w = w_res * base_q_w.unsqueeze(0)
    w = w / (w.mean(dim=1, keepdim=True) + 1e-8)
    return w.detach()


def _multiwindow_ecg_loss(pred, t_ref_det, lw, stride=1):
    """Coupled QRS + ST + T-wave robust loss with symmetric linear baseline detrending."""
    pred_det = _linear_detrend_torch(pred, stride=stride)
    l_elem = F.smooth_l1_loss(pred_det, t_ref_det.expand_as(pred_det), beta=0.035, reduction="none")
    q_end = 130 // stride
    st_s, st_e = 110 // stride, 250 // stride
    tw_s, tw_e = 210 // stride, 455 // stride
    l_qrs = (l_elem[:, :, :q_end].mean(dim=2) * lw).mean(dim=1)
    l_st = (l_elem[:, :, st_s:st_e].mean(dim=2) * lw).mean(dim=1)
    l_tw = (l_elem[:, :, tw_s:tw_e].mean(dim=2) * lw).mean(dim=1)
    return 1.4 * l_qrs + 0.9 * l_st + 1.5 * l_tw


def _screen_masks_multi_dz(
    dt,
    unique_masks,
    ep_list,
    t_ref_det_half,
    base_q_w,
    bzr_vals=(1.30, 0.62),
    l8_grid=None,
    dz_grid_vals=None,
    chunk_size=36,
    dt_sample_offs=(-3, -2, -1, 0, 1, 2, 3),
):
    """
    Fast multi-(ep, bzr, dz, dt) screening reusing a single Eikonal solve per unique scar mask
    and a single Vm computation across all precordial electrode vertical shifts dz.
    Returns arrays of shape (M,): best_loss, best_dz, best_dt, best_bzr, best_ep_idx.
    """
    dev = dt.device
    n_tot = unique_masks.shape[0]
    if l8_grid is None:
        l8_grid = dt.l8_grid
        dz_grid_vals = dt.dz_grid_vals
    n_dz = int(l8_grid.shape[0])
    dz_pen_t = torch.tensor(_DZ_REG * (dz_grid_vals ** 2), dtype=torch.float32, device=dev)

    best_loss = np.full(n_tot, 1e18, dtype=np.float64)
    best_dz = np.zeros(n_tot, dtype=np.float64)
    best_dt = np.zeros(n_tot, dtype=np.float64)
    best_bzr = np.full(n_tot, bzr_vals[0], dtype=np.float64)
    best_ep_idx = np.zeros(n_tot, dtype=np.int32)

    t_len = t_ref_det_half.shape[-1]
    lw_fixed = base_q_w.unsqueeze(0)

    with torch.no_grad():
        for st in range(0, n_tot, chunk_size):
            ed = min(n_tot, st + chunk_size)
            bsz = ed - st
            m_t = torch.tensor(unique_masks[st:ed], dtype=torch.float32, device=dev)
            ones_cv = torch.ones((bsz,), dtype=torch.float32, device=dev)
            lat_nom, p_s, p_bz = dt.compute_lat_and_bz(m_t, ones_cv)

            chunk_best_l = torch.full((bsz,), 1e18, dtype=torch.float32, device=dev)
            chunk_best_dz = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            chunk_best_dt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            chunk_best_bzr = torch.full((bsz,), float(bzr_vals[0]), dtype=torch.float32, device=dev)
            chunk_best_ei = torch.zeros((bsz,), dtype=torch.long, device=dev)

            dz_vals_t = torch.tensor(dz_grid_vals, dtype=torch.float32, device=dev)
            lw_bd = lw_fixed.expand(bsz * n_dz, -1)

            for ei, ep_vec in enumerate(ep_list):
                cv_v, amx_v, amn_v, gtm_v, dt_v, gn_v = ep_vec
                lat_e = lat_nom / float(cv_v)
                amx_t = torch.full((bsz,), float(amx_v), dtype=torch.float32, device=dev)
                amn_t = torch.full((bsz,), float(amn_v), dtype=torch.float32, device=dev)
                gtm_t = torch.full((bsz,), float(gtm_v), dtype=torch.float32, device=dev)
                dt_base_t = torch.full((bsz * n_dz,), float(dt_v), dtype=torch.float32, device=dev)

                for bzr_v in bzr_vals:
                    bzr_t = torch.full((bsz,), float(bzr_v), dtype=torch.float32, device=dev)
                    vm = dt.compute_vm_from_lat(lat_e, p_s, p_bz, amx_t, amn_t, gtm_t, bzr_t, stride=2)
                    # Project all D dz values simultaneously: (bsz, D, 8, T/2)
                    ecg_all = torch.einsum("dln,bnt->bdlt", l8_grid, vm)
                    ecg_all = ecg_all - 0.5 * (ecg_all[:, :, :, 0:1] + ecg_all[:, :, :, -1:])
                    ecg_all = ecg_all * (dt.mv_scale * float(gn_v))
                    ecg_flat = ecg_all.reshape(bsz * n_dz, 8, t_len)
                    ecg_sh0 = dt.shift_ecg_batch(ecg_flat, dt_base_t, stride=2)

                    for off_s in dt_sample_offs:
                        if off_s == 0:
                            pr_s = ecg_sh0
                        elif off_s > 0:
                            pr_s = F.pad(ecg_sh0[:, :, : t_len - off_s], (off_s, 0))
                        else:
                            pr_s = F.pad(ecg_sh0[:, :, -off_s:], (0, -off_s))
                        l_bd = _multiwindow_ecg_loss(pr_s, t_ref_det_half, lw_bd, stride=2).view(bsz, n_dz)
                        l_bd = l_bd + dz_pen_t.unsqueeze(0)
                        min_l, min_di = l_bd.min(dim=1)
                        better = min_l < chunk_best_l
                        if better.any():
                            chunk_best_l = torch.where(better, min_l, chunk_best_l)
                            chunk_best_dz = torch.where(better, dz_vals_t[min_di], chunk_best_dz)
                            dt_cand = float(np.clip(float(dt_v) + 2.0 * off_s, -14.0, 14.0))
                            chunk_best_dt = torch.where(better, torch.full_like(chunk_best_dt, dt_cand), chunk_best_dt)
                            chunk_best_bzr = torch.where(better, torch.full_like(chunk_best_bzr, float(bzr_v)), chunk_best_bzr)
                            chunk_best_ei = torch.where(better, torch.full_like(chunk_best_ei, ei), chunk_best_ei)

            best_loss[st:ed] = chunk_best_l.cpu().numpy()
            best_dz[st:ed] = chunk_best_dz.cpu().numpy()
            best_dt[st:ed] = chunk_best_dt.cpu().numpy()
            best_bzr[st:ed] = chunk_best_bzr.cpu().numpy()
            best_ep_idx[st:ed] = chunk_best_ei.cpu().numpy()

    return best_loss, best_dz, best_dt, best_bzr, best_ep_idx


def _run_gpu_field_opt(dt, phi_basis, chosen, t_ref_det_half, t_ref_det_third, base_q_w, n_iters=56):
    """
    Batched pure-GPU differentiable optimization over multi-lobe + harmonic transmural scar fields
    with ALL lanes optimizing elec_dz_cm freely (exact degree-4 L8(dz) polynomial).
    """
    dev = dt.device
    bsz = len(chosen)

    c1_init = np.zeros((bsz, 3), dtype=np.float32)
    c2_init = np.zeros((bsz, 3), dtype=np.float32)
    r1_init = np.ones((bsz, 3), dtype=np.float32) * 1.65
    r2_init = np.ones((bsz, 3), dtype=np.float32) * 1.55
    a1_init = np.ones((bsz,), dtype=np.float32) * 0.85
    a2_init = np.zeros((bsz,), dtype=np.float32)
    is_bi = np.zeros((bsz,), dtype=bool)
    started_sub = np.zeros((bsz,), dtype=bool)
    lam_init = np.zeros((bsz,), dtype=np.float32)
    bzr_init = np.zeros((bsz,), dtype=np.float32)
    dz_init = np.zeros((bsz,), dtype=np.float32)
    cv_init = np.zeros((bsz,), dtype=np.float32)
    amx_init = np.zeros((bsz,), dtype=np.float32)
    amn_init = np.zeros((bsz,), dtype=np.float32)
    gtm_init = np.zeros((bsz,), dtype=np.float32)
    dt_init = np.zeros((bsz,), dtype=np.float32)
    gn_init = np.zeros((bsz,), dtype=np.float32)

    for b, item in enumerate(chosen):
        cs, rs, sub, bzr, dz_s, bi_flag, dt_s, ep_b = item
        c1_init[b] = cs[0]
        r1_init[b] = np.clip(float(rs[0]) * 0.78, 1.25, 1.85)
        is_bi[b] = bi_flag
        started_sub[b] = sub
        if bi_flag and len(cs) == 2:
            c2_init[b] = cs[1]
            r2_init[b] = np.clip(float(rs[1]) * 0.82, 1.25, 1.70)
            a2_init[b] = 0.85
            lam_init[b] = -1.6
        else:
            c2_init[b] = -cs[0]
            a2_init[b] = 0.0
            lam_init[b] = 1.6 if sub else -1.6
        bzr_init[b] = np.arctanh(np.clip((bzr - 0.975) / 0.45, -0.85, 0.85))
        dz_init[b] = np.arctanh(np.clip(dz_s / 2.4, -0.85, 0.85))
        cv_init[b] = np.arctanh(np.clip((ep_b[0] - 1.0) / 0.25, -0.75, 0.75))
        amx_init[b] = np.arctanh(np.clip((ep_b[1] - 330.0) / 55.0, -0.75, 0.75))
        amn_init[b] = np.arctanh(np.clip((ep_b[2] - 190.0) / 45.0, -0.75, 0.75))
        gtm_init[b] = np.arctanh(np.clip(ep_b[3] / 0.65, -0.75, 0.75))
        dt_init[b] = 2.5 * np.arctanh(np.clip(dt_s / 16.0, -0.80, 0.80))
        gn_init[b] = np.arctanh(np.clip((ep_b[5] - 1.0) / 0.16, -0.75, 0.75))

    bi_mask_t = torch.tensor(is_bi.astype(np.float32), device=dev)
    c1_p = torch.tensor(c1_init, device=dev, requires_grad=True)
    c2_p = torch.tensor(c2_init, device=dev, requires_grad=True)
    r1_p = torch.tensor(np.log(r1_init), device=dev, requires_grad=True)
    r2_p = torch.tensor(np.log(r2_init), device=dev, requires_grad=True)
    a1_p = torch.tensor(a1_init, device=dev, requires_grad=True)
    a2_p = torch.tensor(a2_init, device=dev, requires_grad=True)
    w_harm = torch.zeros((bsz, phi_basis.shape[1]), device=dev, requires_grad=True)
    tau_p = torch.full((bsz,), 0.62, device=dev, requires_grad=True)
    lam_p = torch.tensor(lam_init, device=dev, requires_grad=True)

    cv_p = torch.tensor(cv_init, device=dev, requires_grad=True)
    amx_p = torch.tensor(amx_init, device=dev, requires_grad=True)
    amn_p = torch.tensor(amn_init, device=dev, requires_grad=True)
    gtm_p = torch.tensor(gtm_init, device=dev, requires_grad=True)
    bzr_p = torch.tensor(bzr_init, device=dev, requires_grad=True)
    dt_p = torch.tensor(dt_init, device=dev, requires_grad=True)
    dz_p = torch.tensor(dz_init, device=dev, requires_grad=True)
    g_p = torch.tensor(gn_init, device=dev, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [c1_p, c2_p], "lr": 0.11},
            {"params": [r1_p, r2_p, a1_p, a2_p, tau_p, lam_p], "lr": 0.085},
            {"params": [w_harm], "lr": 0.032},
            {"params": [cv_p, amx_p, amn_p, gtm_p, bzr_p, dt_p, dz_p, g_p], "lr": 0.065},
        ]
    )
    lw = base_q_w.unsqueeze(0).expand(bsz, -1)
    decay_step = int(0.62 * n_iters)

    def eval_field():
        s1 = torch.exp(r1_p).clamp(0.75, 4.2)
        s2 = torch.exp(r2_p).clamp(0.75, 4.2)
        d1 = ((dt.pts.unsqueeze(0) - c1_p.unsqueeze(1)) / s1.unsqueeze(1)).pow(2).sum(dim=-1)
        d2 = ((dt.pts.unsqueeze(0) - c2_p.unsqueeze(1)) / s2.unsqueeze(1)).pow(2).sum(dim=-1)
        f1 = F.softplus(a1_p).unsqueeze(1) * torch.exp(-0.5 * d1)
        f2 = (F.softplus(a2_p) * bi_mask_t).unsqueeze(1) * torch.exp(-0.5 * d2)
        h = torch.einsum("bk,nk->bn", w_harm, phi_basis) * 0.22
        lam = F.softplus(lam_p).unsqueeze(1)
        return torch.maximum(f1, f2) + h - tau_p.unsqueeze(1) - lam * (1.0 - dt.tm.unsqueeze(0))

    for it in range(n_iters):
        if it == decay_step:
            for pg in opt.param_groups:
                pg["lr"] *= 0.45
        opt.zero_grad()
        st_cur = 3 if it < decay_step else 2
        tr_cur = t_ref_det_third if st_cur == 3 else t_ref_det_half
        beta = 8.5 + 8.5 * (it / float(n_iters))
        fld = eval_field()
        p_scar = torch.sigmoid(beta * fld) * dt.lv_mask.unsqueeze(0)

        cv = 1.0 + 0.25 * torch.tanh(cv_p)
        amx = 330.0 + 55.0 * torch.tanh(amx_p)
        amn = 190.0 + 45.0 * torch.tanh(amn_p)
        gtm = 0.65 * torch.tanh(gtm_p)
        bzr = 0.975 + 0.45 * torch.tanh(bzr_p)
        dts = 16.0 * torch.tanh(dt_p / 2.5)
        dzs = 2.4 * torch.tanh(dz_p)
        gn = 1.0 + 0.16 * torch.tanh(g_p)

        pr, _, _ = dt.forward_batch(p_scar, cv, amx, amn, gtm, bzr, dts, dzs, gn, stride=st_cur)
        if it in (24, decay_step):
            lw = _adaptive_lead_weights(pr, tr_cur, base_q_w, threshold_mult=3.2, stride=st_cur)
        l_data = _multiwindow_ecg_loss(pr, tr_cur, lw, stride=st_cur)
        l_reg = (
            0.015 * (w_harm ** 2).mean(dim=1)
            + 0.002 * p_scar.mean(dim=1)
            + _DZ_REG * (dzs ** 2)
            + _GAIN_REG * ((gn - 1.0) ** 2)
        )
        (l_data + l_reg).sum().backward()
        opt.step()

    with torch.no_grad():
        fld = eval_field()
        p_scar = torch.sigmoid(15.0 * fld) * dt.lv_mask.unsqueeze(0)
        cv = 1.0 + 0.25 * torch.tanh(cv_p)
        amx = 330.0 + 55.0 * torch.tanh(amx_p)
        amn = 190.0 + 45.0 * torch.tanh(amn_p)
        gtm = 0.65 * torch.tanh(gtm_p)
        bzr = 0.975 + 0.45 * torch.tanh(bzr_p)
        dts = 16.0 * torch.tanh(dt_p / 2.5)
        dzs = 2.4 * torch.tanh(dz_p)
        gn = 1.0 + 0.16 * torch.tanh(g_p)
        pr, _, _ = dt.forward_batch(p_scar, cv, amx, amn, gtm, bzr, dts, dzs, gn, stride=2)
        lw_f = _adaptive_lead_weights(pr, t_ref_det_half, base_q_w, threshold_mult=3.2, stride=2)
        l_f = (_multiwindow_ecg_loss(pr, t_ref_det_half, lw_f, stride=2) + _DZ_REG * (dzs ** 2)).cpu().numpy()

    return {
        "field": fld.cpu().numpy(),
        "loss": l_f,
        "lw": lw_f.cpu().numpy(),
        "cv": cv.cpu().numpy(),
        "amx": amx.cpu().numpy(),
        "amn": amn.cpu().numpy(),
        "gtm": gtm.cpu().numpy(),
        "bzr": bzr.cpu().numpy(),
        "dts": dts.cpu().numpy(),
        "dzs": dzs.cpu().numpy(),
        "gn": gn.cpu().numpy(),
        "lam": F.softplus(lam_p).detach().cpu().numpy(),
        "c1": c1_p.detach().cpu().numpy(),
        "r1": torch.exp(r1_p).clamp(0.75, 4.2).detach().cpu().numpy(),
        "is_bi": is_bi,
        "started_sub": started_sub,
    }


def _polish_candidates_exact_lat(dt, candidates, t_ref_det_full, base_q_w, n_iters=50):
    """
    Fast zero-Eikonal full-resolution (T=480) coupled 2-branch (chronic vs acute) GPU EP polish
    over the top discrete candidate masks simultaneously with elec_dz_cm ALWAYS free.
    Each candidate is (scar_mask, ep_init_dict, mdl_pen).
    """
    dev = dt.device
    n_cand = len(candidates)
    bsz = 2 * n_cand

    lat_bases = []
    ps_list = []
    pbz_list = []
    cv_init, amx_init, amn_init, gtm_init, bzr_init, dt_init, dz_init, gn_init = [], [], [], [], [], [], [], []
    mdl_pens = []

    bzr_is_chronic = []
    for mask, ep_init, mdl_pen in candidates:
        dt.geom.set_scar_mask(mask)
        lat_nom = dt.prop.simulate_lat(NOMINAL_EP_PARAMS).astype(np.float32)
        ps = (mask == 1).astype(np.float32)
        pbz = (mask == 2).astype(np.float32)
        for is_chr in (True, False):
            lat_bases.append(lat_nom)
            ps_list.append(ps)
            pbz_list.append(pbz)
            bzr_is_chronic.append(is_chr)
            cv_init.append(np.arctanh(np.clip((ep_init["cv_scale"] - 1.0) / 0.25, -0.9, 0.9)))
            amx_init.append(np.arctanh(np.clip((ep_init["apd_max"] - 330.0) / 55.0, -0.9, 0.9)))
            amn_init.append(np.arctanh(np.clip((ep_init["apd_min"] - 190.0) / 45.0, -0.9, 0.9)))
            gtm_init.append(np.arctanh(np.clip(ep_init["g_tm"] / 0.65, -0.9, 0.9)))
            bzr_init.append(0.0)
            dt_init.append(2.5 * np.arctanh(np.clip(ep_init["dt_shift_ms"] / 16.0, -0.9, 0.9)))
            dz_init.append(np.arctanh(np.clip(ep_init["elec_dz_cm"] / 2.4, -0.9, 0.9)))
            gn_init.append(np.arctanh(np.clip((ep_init["global_gain"] - 1.0) / 0.16, -0.9, 0.9)))
            mdl_pens.append(float(mdl_pen))

    lat_base_t = torch.tensor(np.stack(lat_bases), dtype=torch.float32, device=dev)
    ps_t = torch.tensor(np.stack(ps_list), dtype=torch.float32, device=dev)
    pbz_t = torch.tensor(np.stack(pbz_list), dtype=torch.float32, device=dev)
    bzr_mid_t = torch.tensor([1.295 if c else 0.635 for c in bzr_is_chronic], dtype=torch.float32, device=dev)
    bzr_amp_t = torch.tensor([0.145 if c else 0.125 for c in bzr_is_chronic], dtype=torch.float32, device=dev)

    cv_p = torch.tensor(cv_init, dtype=torch.float32, device=dev, requires_grad=True)
    amx_p = torch.tensor(amx_init, dtype=torch.float32, device=dev, requires_grad=True)
    amn_p = torch.tensor(amn_init, dtype=torch.float32, device=dev, requires_grad=True)
    gtm_p = torch.tensor(gtm_init, dtype=torch.float32, device=dev, requires_grad=True)
    bzr_p = torch.tensor(bzr_init, dtype=torch.float32, device=dev, requires_grad=True)
    dt_p = torch.tensor(dt_init, dtype=torch.float32, device=dev, requires_grad=True)
    dz_p = torch.tensor(dz_init, dtype=torch.float32, device=dev, requires_grad=True)
    g_p = torch.tensor(gn_init, dtype=torch.float32, device=dev, requires_grad=True)

    opt = torch.optim.Adam([cv_p, amx_p, amn_p, gtm_p, bzr_p, dt_p, dz_p, g_p], lr=0.05)
    lw = base_q_w.unsqueeze(0).expand(bsz, -1)
    t_ref_det_half = _linear_detrend_torch(t_ref_det_full[:, :, ::2], stride=2)
    half_steps = int(0.57 * n_iters)

    for it in range(n_iters):
        if it == half_steps:
            for pg in opt.param_groups:
                pg["lr"] = 0.020
        opt.zero_grad()
        st_cur = 2 if it < half_steps else 1
        tr_cur = t_ref_det_half if st_cur == 2 else t_ref_det_full
        cv = 1.0 + 0.25 * torch.tanh(cv_p)
        amx = 330.0 + 55.0 * torch.tanh(amx_p)
        amn = 190.0 + 45.0 * torch.tanh(amn_p)
        gtm = 0.65 * torch.tanh(gtm_p)
        bzr = bzr_mid_t + bzr_amp_t * torch.tanh(bzr_p)
        dts = 16.0 * torch.tanh(dt_p / 2.5)
        dzs = 2.4 * torch.tanh(dz_p)
        gn = 1.0 + 0.16 * torch.tanh(g_p)
        pr = dt.forward_from_fixed_lat(lat_base_t, ps_t, pbz_t, cv, amx, amn, gtm, bzr, dts, dzs, gn, stride=st_cur)
        if it == half_steps:
            lw = _adaptive_lead_weights(pr, t_ref_det_full, base_q_w, threshold_mult=3.2, stride=1)
        l = _multiwindow_ecg_loss(pr, tr_cur, lw, stride=st_cur) + _DZ_REG * (dzs ** 2) + _GAIN_REG * ((gn - 1.0) ** 2)
        l.sum().backward()
        opt.step()

    with torch.no_grad():
        cv = 1.0 + 0.25 * torch.tanh(cv_p)
        amx = 330.0 + 55.0 * torch.tanh(amx_p)
        amn = 190.0 + 45.0 * torch.tanh(amn_p)
        gtm = 0.65 * torch.tanh(gtm_p)
        bzr = bzr_mid_t + bzr_amp_t * torch.tanh(bzr_p)
        dts = 16.0 * torch.tanh(dt_p / 2.5)
        dzs = 2.4 * torch.tanh(dz_p)
        gn = 1.0 + 0.16 * torch.tanh(g_p)
        pr = dt.forward_from_fixed_lat(lat_base_t, ps_t, pbz_t, cv, amx, amn, gtm, bzr, dts, dzs, gn, stride=1)
        lw_eval = base_q_w.unsqueeze(0).expand(bsz, -1)
        l_raw = _multiwindow_ecg_loss(pr, t_ref_det_full, lw_eval, stride=1)
        l_tot = (l_raw + _DZ_REG * (dzs ** 2) + _GAIN_REG * ((gn - 1.0) ** 2)).cpu().numpy()
        scores = l_tot + np.asarray(mdl_pens, dtype=np.float64)
        bi = int(np.argmin(scores))
        ci = bi // 2
        return (
            float(scores[bi]),
            candidates[ci][0],
            {
                "cv_scale": float(cv[bi]),
                "apd_max": float(amx[bi]),
                "apd_min": float(amn[bi]),
                "g_tm": float(gtm[bi]),
                "apd_bz_ratio": float(bzr[bi]),
                "dt_shift_ms": float(dts[bi]),
                "elec_dz_cm": float(dzs[bi]),
                "global_gain": float(gn[bi]),
            },
            _adaptive_lead_weights(pr[bi : bi + 1], t_ref_det_full, base_q_w, threshold_mult=3.2, stride=1)[0].cpu().numpy(),
        )


def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    """
    Physiology- and anatomy-aware inverse inference of 3D myocardial infarction and cardiac EP state.
    Executes batched differentiable cardiac electrophysiology on PyTorch CUDA (GB10) deterministically.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dt = _DifferentiableCardiacDT(mesh_dict, meta_dict, device=device)
    pts = dt.geom.node_xyz
    tv = dt.geom.node_vc["tv"]
    tm = dt.geom.node_vc["tm"]
    aha = dt.geom.aha
    lv = tv < 0.5
    n_nodes = dt.n_nodes

    ecg_raw_obs = np.asarray(ecg_observed, dtype=np.float64)
    base_q_np = _estimate_physiological_lead_quality(ecg_raw_obs)
    base_q_w = torch.tensor(base_q_np, dtype=torch.float32, device=device)

    t_raw_full = torch.tensor(ecg_raw_obs, dtype=torch.float32, device=device).unsqueeze(0)
    t_ref_det_full = _linear_detrend_torch(t_raw_full, stride=1)
    t_ref_det_half = _linear_detrend_torch(t_raw_full[:, :, ::2], stride=2)
    t_ref_det_third = _linear_detrend_torch(t_raw_full[:, :, ::3], stride=3)

    # Smooth 3D + ventricular-coordinate harmonic basis for irregular scar boundaries
    p_norm = dt.pts / 4.5
    phi_basis = torch.stack(
        [
            torch.ones_like(p_norm[:, 0]),
            p_norm[:, 0], p_norm[:, 1], p_norm[:, 2],
            p_norm[:, 0] ** 2, p_norm[:, 1] ** 2, p_norm[:, 2] ** 2,
            p_norm[:, 0] * p_norm[:, 1], p_norm[:, 0] * p_norm[:, 2], p_norm[:, 1] * p_norm[:, 2],
            torch.sin(2.0 * np.pi * dt.ab), torch.cos(2.0 * np.pi * dt.ab),
            torch.sin(2.0 * np.pi * dt.rt), torch.cos(2.0 * np.pi * dt.rt),
        ],
        dim=-1,
    )

    # ------------------------------------------------------------------
    # Stage 1: Exact-LAT Healthy Null-Hypothesis Baseline Fit (ZERO Eikonal calls!)
    # All 6 lanes optimize elec_dz_cm freely from diverse (dt, dz) starts at full T=480.
    # ------------------------------------------------------------------
    b0 = 6
    lat_h_b = dt.lat_healthy_nom.unsqueeze(0).expand(b0, -1)
    z_scar_b = torch.zeros((b0, n_nodes), dtype=torch.float32, device=device)
    cv_p0 = torch.zeros(b0, device=device, requires_grad=True)
    amx_p0 = torch.zeros(b0, device=device, requires_grad=True)
    amn_p0 = torch.zeros(b0, device=device, requires_grad=True)
    gtm_p0 = torch.full((b0,), 0.4, device=device, requires_grad=True)
    dt_p0 = torch.tensor([-1.4, 0.0, 1.4, -1.0, 0.0, 1.0], device=device, requires_grad=True)
    dz_p0 = torch.tensor([-0.65, 0.0, 0.65, 0.65, 0.0, -0.65], device=device, requires_grad=True)
    g_p0 = torch.zeros(b0, device=device, requires_grad=True)

    opt0 = torch.optim.Adam([cv_p0, amx_p0, amn_p0, gtm_p0, dt_p0, dz_p0, g_p0], lr=0.10)
    lw0 = base_q_w.unsqueeze(0).expand(b0, -1)
    bzr_h = torch.full((b0,), 1.30, device=device)
    for it in range(36):
        if it == 24:
            for pg in opt0.param_groups:
                pg["lr"] = 0.04
        opt0.zero_grad()
        st0 = 2 if it < 24 else 1
        tr0 = t_ref_det_half if st0 == 2 else t_ref_det_full
        cv = 1.0 + 0.25 * torch.tanh(cv_p0)
        amx = 330.0 + 55.0 * torch.tanh(amx_p0)
        amn = 190.0 + 45.0 * torch.tanh(amn_p0)
        gtm = 0.65 * torch.tanh(gtm_p0)
        dts = 16.0 * torch.tanh(dt_p0 / 2.5)
        dzs = 2.4 * torch.tanh(dz_p0)
        gn = 1.0 + 0.16 * torch.tanh(g_p0)
        pr = dt.forward_from_fixed_lat(lat_h_b, z_scar_b, z_scar_b, cv, amx, amn, gtm, bzr_h, dts, dzs, gn, stride=st0)
        l = _multiwindow_ecg_loss(pr, tr0, lw0, stride=st0) + _DZ_REG * (dzs ** 2) + _GAIN_REG * ((gn - 1.0) ** 2)
        l.sum().backward()
        opt0.step()

    with torch.no_grad():
        cv = 1.0 + 0.25 * torch.tanh(cv_p0)
        amx = 330.0 + 55.0 * torch.tanh(amx_p0)
        amn = 190.0 + 45.0 * torch.tanh(amn_p0)
        gtm = 0.65 * torch.tanh(gtm_p0)
        dts = 16.0 * torch.tanh(dt_p0 / 2.5)
        dzs = 2.4 * torch.tanh(dz_p0)
        gn = 1.0 + 0.16 * torch.tanh(g_p0)
        pr0 = dt.forward_from_fixed_lat(lat_h_b, z_scar_b, z_scar_b, cv, amx, amn, gtm, bzr_h, dts, dzs, gn, stride=1)
        l0_pen = _multiwindow_ecg_loss(pr0, t_ref_det_full, lw0, stride=1) + _DZ_REG * (dzs ** 2) + _GAIN_REG * ((gn - 1.0) ** 2)
        bi_all = int(torch.argmin(l0_pen).item())
        healthy_loss = float(l0_pen[bi_all].item())
        ep0_best = (
            float(cv[bi_all]), float(amx[bi_all]), float(amn[bi_all]),
            float(gtm[bi_all]), float(dts[bi_all]), float(gn[bi_all]),
        )
        # Safe interior baseline preventing Stage-1 healthy-null saturation on large/bifocal MI
        ep0_safe = (
            float(np.clip(ep0_best[0], 0.86, 1.14)),
            float(np.clip(ep0_best[1], 305.0, 362.0)),
            float(np.clip(ep0_best[2], 175.0, 212.0)),
            float(np.clip(ep0_best[3], -0.08, 0.45)),
            float(np.clip(ep0_best[4], -12.0, 12.0)),
            1.0,
        )
        dz0_best = float(dzs[bi_all])
        lw_healthy = _adaptive_lead_weights(
            pr0[bi_all : bi_all + 1], t_ref_det_full, base_q_w, threshold_mult=3.2, stride=1
        )[0].cpu().numpy()

        # Unbiased nominal QRS-onset alignment at dz=0 (immune to healthy-null EP/dz warping on large/bifocal MI)
        pr_nom = dt.forward_from_fixed_lat(
            lat_h_b[:1], z_scar_b[:1], z_scar_b[:1],
            torch.tensor([1.0], device=device),
            torch.tensor([float(NOMINAL_EP_PARAMS["apd_max"])], device=device),
            torch.tensor([float(NOMINAL_EP_PARAMS["apd_min"])], device=device),
            torch.tensor([float(NOMINAL_EP_PARAMS["g_tm"])], device=device),
            torch.tensor([1.30], device=device),
            torch.tensor([0.0], device=device),
            torch.tensor([0.0], device=device),
            torch.tensor([1.0], device=device),
            stride=1,
        )
        best_dt_nom, best_qrs_l = 0.0, 1e18
        lw1 = base_q_w.unsqueeze(0)
        for off in range(-12, 13):
            if off == 0:
                ps = pr_nom
            elif off > 0:
                ps = F.pad(pr_nom[:, :, : dt.n_samples - off], (off, 0))
            else:
                ps = F.pad(pr_nom[:, :, -off:], (0, -off))
            ps_det = _linear_detrend_torch(ps, stride=1)
            lq = (
                F.smooth_l1_loss(ps_det[:, :, :165], t_ref_det_full[:, :, :165], beta=0.035, reduction="none")
                .mean(dim=2)
                * lw1
            ).mean().item()
            if lq < best_qrs_l:
                best_qrs_l, best_dt_nom = lq, float(off)

        ep0_neutral = (
            1.0,
            float(NOMINAL_EP_PARAMS["apd_max"]),
            float(NOMINAL_EP_PARAMS["apd_min"]),
            float(NOMINAL_EP_PARAMS["g_tm"]),
            best_dt_nom,
            1.0,
        )

    aha_centers = {}
    aha_rt = {}
    aha_ab = {}
    rt_arr = dt.geom.node_vc["rt"]
    ab_arr = dt.geom.node_vc["ab_cut"]
    for seg in range(1, 18):
        sel = (aha == seg) & lv
        if np.any(sel):
            aha_centers[seg] = pts[sel].mean(axis=0)
            ang = 2.0 * np.pi * rt_arr[sel]
            aha_rt[seg] = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) / (2.0 * np.pi) % 1.0)
            aha_ab[seg] = float(np.mean(ab_arr[sel]))

    # Unbiased multi-CV neutral grid (zero extra Eikonal solves since LAT scales as 1/cv_scale!)
    ep_cv_lo = (0.88, 350.0, 198.0, 0.25, best_dt_nom, 1.0)
    ep_cv_hi = (1.12, 315.0, 182.0, 0.25, best_dt_nom, 1.0)

    # ------------------------------------------------------------------
    # Stage 2: Fast Multi-dz, Multi-dt, Multi-CV 17-AHA Global Seeding (34 Eikonal solves total!)
    # Guarantees dedicated refinement slots for BOTH top-2 transmural AND top-2 subendocardial seeds,
    # each initialized at its own optimal (elec_dz, dt_shift, ep0) with elec_dz FREE!
    # ------------------------------------------------------------------
    single_masks, single_meta = [], []
    for seg, c_xyz in aha_centers.items():
        d = np.linalg.norm(pts - c_xyz[None, :], axis=1)
        for sub, rad in ((False, 2.2), (True, 2.15)):
            m = lv & (d < rad) & ((tm > 0.45) if sub else True)
            single_masks.append(m.astype(np.float32))
            single_meta.append(([c_xyz], [rad], sub, seg))

    ep_screen_list = [ep0_safe, ep0_neutral]
    s_loss, s_dz, s_dt, _, s_ei = _screen_masks_multi_dz(
        dt, np.stack(single_masks), ep_screen_list, t_ref_det_half, base_q_w, chunk_size=36
    )

    chosen_s = []
    # Top-2 distinct transmural seeds (chronic + acute, dz FREE)
    used_tm = set()
    for idx in np.argsort(s_loss):
        idx = int(idx)
        cs, rs, sub, seg = single_meta[idx]
        if sub or seg in used_tm:
            continue
        used_tm.add(seg)
        ep_init = ep_screen_list[int(s_ei[idx])]
        chosen_s.append((cs, rs, False, 1.30, float(s_dz[idx]), False, float(s_dt[idx]), ep_init))
        chosen_s.append((cs, rs, False, 0.62, float(s_dz[idx]), False, float(s_dt[idx]), ep_init))
        if len(used_tm) >= 2:
            break

    # Top-2 distinct subendocardial seeds (chronic + acute, dz FREE)
    used_sub = set()
    for idx in np.argsort(s_loss):
        idx = int(idx)
        cs, rs, sub, seg = single_meta[idx]
        if (not sub) or seg in used_sub:
            continue
        used_sub.add(seg)
        ep_init = ep_screen_list[int(s_ei[idx])]
        chosen_s.append((cs, rs, True, 1.30, float(s_dz[idx]), False, float(s_dt[idx]), ep_init))
        chosen_s.append((cs, rs, True, 0.62, float(s_dz[idx]), False, float(s_dt[idx]), ep_init))
        if len(used_sub) >= 2:
            break

    # Stage 3A: Refine stratified single-lobe candidates (B=8: 4 transmural + 4 subendo, ALL dz FREE!)
    res_s = _run_gpu_field_opt(dt, phi_basis, chosen_s, t_ref_det_half, t_ref_det_third, base_q_w, n_iters=56)
    best_s_idx = int(np.argmin(res_s["loss"]))

    # ------------------------------------------------------------------
    # Stage 3B: General Multi-Foci Bifocal Seeding & Free-dz Refinement
    # Filters to genuinely distinct-wall pairs (circumferential >= 90 deg or basal-apical >= 0.45)
    # and screens across multi-CV x multi-bzr x ALL 5 dz values with zero extra Eikonal solves!
    # ------------------------------------------------------------------
    lobe1_bool = (res_s["field"][best_s_idx] > 0.0) & lv
    c1_best = res_s["c1"][best_s_idx]
    r1_best = float(np.mean(res_s["r1"][best_s_idx]))
    ep_s_best = (
        float(np.clip(res_s["cv"][best_s_idx], 0.84, 1.16)),
        float(np.clip(res_s["amx"][best_s_idx], 300.0, 370.0)),
        float(np.clip(res_s["amn"][best_s_idx], 172.0, 215.0)),
        float(np.clip(res_s["gtm"][best_s_idx], -0.10, 0.50)),
        float(np.clip(res_s["dts"][best_s_idx], -12.0, 12.0)),
        1.0,
    )
    ep_s_faster = (
        float(min(1.18, ep_s_best[0] * 1.12)),
        ep_s_best[1],
        ep_s_best[2],
        ep_s_best[3],
        float(np.clip(ep_s_best[4] + 2.0, -12.0, 12.0)),
        1.0,
    )

    rep_segs = [s for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 17) if s in aha_centers]
    pair_masks, pair_meta = [], []
    for i_a in range(len(rep_segs)):
        for i_b in range(i_a + 1, len(rep_segs)):
            s1, s2 = rep_segs[i_a], rep_segs[i_b]
            c1, c2 = aha_centers[s1], aha_centers[s2]
            if np.linalg.norm(c1 - c2) < 4.0:
                continue
            drt = abs(aha_rt[s1] - aha_rt[s2])
            drt = min(drt, 1.0 - drt)
            dab = abs(aha_ab[s1] - aha_ab[s2])
            if drt < 0.25 and dab < 0.45:
                continue
            m2 = lv & (
                (np.linalg.norm(pts - c1[None, :], axis=1) < 1.80)
                | (np.linalg.norm(pts - c2[None, :], axis=1) < 1.80)
            )
            pair_masks.append(m2.astype(np.float32))
            pair_meta.append(([c1, c2], [1.80, 1.80]))

    # Multi-CV neutral screening across all distinct-wall pairs (zero extra Eikonal solves!)
    bi_ep_list = [ep_cv_lo, ep0_neutral, ep_cv_hi]
    p_loss, p_dz, p_dt, _, p_ei = _screen_masks_multi_dz(
        dt, np.stack(pair_masks), bi_ep_list, t_ref_det_half, base_q_w, chunk_size=36
    )

    # Residual-guided 2nd-lobe addition around best Stage-3A single-lobe scar (multi-CV + multi-dz!)
    res_masks, res_meta = [], []
    for seg, c2_xyz in aha_centers.items():
        if np.linalg.norm(c2_xyz - c1_best) < 3.4:
            continue
        m2 = lobe1_bool | (lv & (np.linalg.norm(pts - c2_xyz[None, :], axis=1) < 1.80))
        res_masks.append(m2.astype(np.float32))
        res_meta.append(([c1_best, c2_xyz], [max(1.55, r1_best), 1.80]))

    res_ep_list = [ep_s_best, ep_s_faster]
    r_loss, r_dz, r_dt, _, r_ei = _screen_masks_multi_dz(
        dt, np.stack(res_masks), res_ep_list, t_ref_det_half, base_q_w, chunk_size=36
    )

    # Select top-2 distinct global pairs + top-2 distinct residual pairs -> B=8 bifocal lanes, ALL dz FREE!
    chosen_b = []
    seen_bi = []

    def _add_bi(cs, rs, dz_s, dt_s, ep_b):
        dup = any(
            (np.linalg.norm(cs[0] - o[0]) < 1.5 and np.linalg.norm(cs[1] - o[1]) < 1.5)
            or (np.linalg.norm(cs[0] - o[1]) < 1.5 and np.linalg.norm(cs[1] - o[0]) < 1.5)
            for o in seen_bi
        )
        if not dup:
            seen_bi.append(cs)
            chosen_b.append((cs, rs, False, 1.30, float(dz_s), True, float(dt_s), ep_b))
            chosen_b.append((cs, rs, False, 0.62, float(dz_s), True, float(dt_s), ep_b))
            return True
        return False

    for idx in np.argsort(p_loss):
        idx = int(idx)
        cs, rs = pair_meta[idx]
        _add_bi(cs, rs, p_dz[idx], p_dt[idx], bi_ep_list[int(p_ei[idx])])
        if len(seen_bi) >= 2:
            break
    for idx in np.argsort(r_loss):
        idx = int(idx)
        cs, rs = res_meta[idx]
        _add_bi(cs, rs, r_dz[idx], r_dt[idx], res_ep_list[int(r_ei[idx])])
        if len(seen_bi) >= 4:
            break

    res_b = _run_gpu_field_opt(dt, phi_basis, chosen_b, t_ref_det_half, t_ref_det_third, base_q_w, n_iters=58)

    # ------------------------------------------------------------------
    # Stage 4: Full-Resolution (T=480) Discrete Thresholding + Subendo Gate +
    #          Exact-LAT Coupled Free-dz EP Polish on Top Candidates + MDL Selection
    # ------------------------------------------------------------------
    pool = []
    for bi in np.argsort(res_s["loss"][:4])[:2]:
        pool.append((res_s, int(bi)))
    for bi in np.argsort(res_s["loss"][4:])[:2]:
        pool.append((res_s, int(bi) + 4))
    for bi in np.argsort(res_b["loss"])[:3]:
        pool.append((res_b, int(bi)))

    disc_masks, disc_ep, disc_cat = [], [], []
    seen_mask_bytes = set()

    def _add_disc(mask_arr, ep_tuple, cat_name):
        key = (mask_arr.tobytes(), cat_name)
        if key not in seen_mask_bytes:
            seen_mask_bytes.add(key)
            disc_masks.append(mask_arr)
            disc_ep.append(ep_tuple)
            disc_cat.append(cat_name)

    for r_pack, b in pool:
        fld = r_pack["field"][b]
        lam_b = float(r_pack["lam"][b])
        bi_flag = bool(r_pack["is_bi"][b])
        sub_flag = bool(r_pack["started_sub"][b])
        ep_tuple = (
            float(r_pack["cv"][b]),
            float(r_pack["amx"][b]),
            float(r_pack["amn"][b]),
            float(r_pack["gtm"][b]),
            float(r_pack["bzr"][b]),
            float(r_pack["dts"][b]),
            float(r_pack["dzs"][b]),
            float(r_pack["gn"][b]),
        )
        cat_main = "bi" if bi_flag else "tm"
        for th in (-0.06, -0.02, 0.02, 0.06):
            s_bool = (fld > th) & lv
            if np.any(s_bool):
                _add_disc(build_border_zone_halo(pts, tv, s_bool, bz_radius_cm=dt.bz_radius), ep_tuple, cat_main)
            if (not bi_flag) and (sub_flag or lam_b > 0.35):
                s_sub = s_bool & (tm > 0.45)
                if np.any(s_sub):
                    _add_disc(build_border_zone_halo(pts, tv, s_sub, bz_radius_cm=dt.bz_radius), ep_tuple, "sub")

    # Score all discrete candidates rapidly at stride=2 and pick best per category for full T=480 exact-LAT polish
    best_per_cat = {}
    with torch.no_grad():
        lw_eval = base_q_w.unsqueeze(0)
        for st in range(0, len(disc_masks), 24):
            ed = min(len(disc_masks), st + 24)
            sub_m = disc_masks[st:ed]
            sub_ep = disc_ep[st:ed]
            bsz_c = ed - st
            ps_d = torch.tensor(np.stack([(m == 1).astype(np.float32) for m in sub_m]), device=device)
            pr_d, _, _ = dt.forward_batch(
                ps_d,
                torch.tensor([e[0] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[1] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[2] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[3] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[4] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[5] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[6] for e in sub_ep], dtype=torch.float32, device=device),
                torch.tensor([e[7] for e in sub_ep], dtype=torch.float32, device=device),
                stride=2,
            )
            ld = _multiwindow_ecg_loss(pr_d, t_ref_det_half, lw_eval.expand(bsz_c, -1), stride=2).cpu().numpy()
            for j in range(bsz_c):
                k = st + j
                cat = disc_cat[k]
                e = sub_ep[j]
                mdl_pen = 0.011 + (0.003 if cat == "bi" else 0.0)
                sc = float(ld[j]) + mdl_pen + _DZ_REG * (e[6] ** 2) + _GAIN_REG * ((e[7] - 1.0) ** 2)
                if cat not in best_per_cat or sc < best_per_cat[cat][0]:
                    ep_d = {
                        "cv_scale": float(e[0]),
                        "apd_max": float(e[1]),
                        "apd_min": float(e[2]),
                        "g_tm": float(e[3]),
                        "apd_bz_ratio": float(e[4]),
                        "dt_shift_ms": float(e[5]),
                        "elec_dz_cm": float(e[6]),
                        "global_gain": float(e[7]),
                    }
                    best_per_cat[cat] = (sc, sub_m[j], ep_d, mdl_pen)

    # Default to healthy null-hypothesis solution
    best_score = healthy_loss
    best_mask = np.zeros(n_nodes, dtype=np.int32)
    best_ep = {
        "cv_scale": ep0_best[0],
        "apd_max": ep0_best[1],
        "apd_min": ep0_best[2],
        "g_tm": ep0_best[3],
        "apd_bz_ratio": float(NOMINAL_EP_PARAMS["apd_bz_ratio"]),
        "dt_shift_ms": ep0_best[4],
        "elec_dz_cm": dz0_best,
        "global_gain": ep0_best[5],
    }
    best_lw = lw_healthy

    # Polish the best transmural, subendocardial, and bifocal discrete masks simultaneously with exact LAT!
    polish_list = [(v[1], v[2], v[3]) for v in best_per_cat.values()]
    if polish_list:
        p_score, p_mask, p_ep, p_lw = _polish_candidates_exact_lat(
            dt, polish_list, t_ref_det_full, base_q_w, n_iters=42
        )
        if p_score < best_score:
            best_score = p_score
            best_mask = p_mask
            best_ep = p_ep
            best_lw = p_lw

    # Final exact forward ECG reconstruction via repaired cardiac_dt.simulation (at dt_shift_ms = 0)
    _, _, _, ecg_recon = forward_simulate(
        mesh_dict=mesh_dict,
        scar_mask=best_mask,
        params_dict=best_ep,
        mv_gain_scale=dt.mv_scale,
        cycle_length=dt.n_samples,
    )

    return {
        "node_labels": best_mask.astype(np.int32),
        "ep_params": best_ep,
        "ecg_reconstructed": np.asarray(ecg_recon, dtype=np.float64),
        "suspect_lead_weights": np.asarray(best_lw, dtype=np.float64),
    }
EOF

echo "Reference Cardiac Digital Twin solution installed successfully."
