"""Whole-organ cardiac electrophysiology model with spatial APD heterogeneity and infarct remodeling."""

import numpy as np


class Electrophysiology:
    def __init__(self, cellular_model, propagation_model, module_name="electrophysiology_module", verbose=False):
        self.cellular_model = cellular_model
        self.propagation_model = propagation_model
        self.module_name = module_name
        self.verbose = verbose


class ElectrophysiologyAPDmap(Electrophysiology):
    """
    Reaction-Eikonal transmembrane voltage generator with spatial APD gradients and BZ remodeling.

    NOTE: This starter preserves legacy upstream BZ scaling (multiplying normalised_gradient_map
    instead of actual APD), omits dense-scar excitability attenuation (scar_vm_scale), and uses
    integer-shifted dictionary lookup instead of continuous bilinear interpolation.
    Refer to CONTRACT.md (Part A) for the exact target formulation.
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
        """Compute node-wise APD90 (ms) from ventricular coordinate gradients and BZ remodeling."""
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
        normalised_gradient_map = (gradient_map - np.amin(gradient_map)) / (
            np.amax(gradient_map) - np.amin(gradient_map) + 1e-8
        )

        # Legacy defect: scales normalised_gradient_map instead of actual APD, without clipping.
        bz_ratio = float(param_dict.get("apd_bz_ratio", self.apd_bz_nz_ratio))
        if geometry.bzNodesIndexes is not None and len(geometry.bzNodesIndexes) > 0:
            normalised_gradient_map = normalised_gradient_map.copy()
            normalised_gradient_map[geometry.bzNodesIndexes] = (
                normalised_gradient_map[geometry.bzNodesIndexes] * bz_ratio
            )

        return normalised_gradient_map * (apd_max - apd_min) + apd_min

    def generate_node_vm(self, param_dict, node_lat, node_celltype=None):
        """Synthesize node-wise transmembrane potential Vm(N, T) at 1000 Hz."""
        node_apd = self.generate_node_apd(param_dict)
        n_nodes = node_apd.shape[0]
        t_len = int(self.cycle_length)
        node_vm = np.zeros((n_nodes, t_len), dtype=np.float64)
        for node_i in range(n_nodes):
            ap, upstroke_idx = self.cellular_model.generate_action_potential(
                action_potential_duration=node_apd[node_i], celltype_id=0
            )
            start_i = int(round(float(node_lat[node_i]))) - int(upstroke_idx)
            if start_i >= t_len:
                continue
            if start_i > 0:
                node_vm[node_i, :start_i] = ap[0]
                fill = min(t_len - start_i, ap.shape[0])
                node_vm[node_i, start_i : start_i + fill] = ap[:fill]
            else:
                off = abs(start_i)
                fill = min(t_len, ap.shape[0] - off)
                if fill > 0:
                    node_vm[node_i, :fill] = ap[off : off + fill]
        return node_vm, node_apd

    def simulate_electrophysiology(self, param_dict):
        """Run propagation and cellular transmembrane potential synthesis."""
        node_celltype = self.propagation_model.get_node_celltype()
        lat = self.propagation_model.simulate_lat(param_dict)
        vm, apd = self.generate_node_vm(param_dict, node_lat=lat, node_celltype=node_celltype)
        return lat, apd, vm
